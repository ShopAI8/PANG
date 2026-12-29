#include "internal.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
namespace pang {
namespace {
void read_bytes(std::ifstream& in, void* dst, size_t bytes) {
    if (!in.read(static_cast<char*>(dst), bytes)) throw std::runtime_error("truncated binary input");
}

Data load(const fs::path& bin, const fs::path& labels, bool queries = false) {
    std::ifstream input(bin, std::ios::binary), text(labels);
    if (!input || !text) throw std::runtime_error("cannot open " + bin.string() + " or " + labels.string());
    Id n, d;
    read_bytes(input, &n, sizeof(n));
    read_bytes(input, &d, sizeof(d));
    if (!n || !d || size_t(n) * d > (SIZE_MAX - 8) / sizeof(float) ||
        fs::file_size(bin) != 8 + size_t(n) * d * sizeof(float))
        throw std::runtime_error("unexpected vector shape in " + bin.string());
    Data data;
    data.dim = d;
    data.vectors.resize(size_t(n) * d);
    read_bytes(input, data.vectors.data(), data.vectors.size() * sizeof(float));
    std::string line;
    while (std::getline(text, line)) {
        auto& row = data.labels.emplace_back();
        const char* it = line.data();
        const char* end = it + line.size();
        while (it != end) {
            if (*it == ',' || *it == ' ' || *it == '\r' || *it == '\t') { ++it; continue; }
            Id id;
            auto result = std::from_chars(it, end, id);
            if (result.ec != std::errc{}) throw std::runtime_error("bad label in " + labels.string());
            row.push_back(id);
            it = result.ptr;
        }
        if (!queries && row.empty()) throw std::runtime_error("empty label set in " + labels.string());
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
    }
    if (data.labels.size() != n) throw std::runtime_error("label count mismatch in " + labels.string());
    if (queries)
        for (float x : data.vectors)
            if (!std::isfinite(x)) throw std::runtime_error("nonfinite query in " + bin.string());
    return data;
}

struct Neighbor { Id id; float distance; };
static_assert(sizeof(Neighbor) == 8);

double recall(const Ids& result, const Neighbor* truth, Id k) {
    unsigned hits = 0, valid = 0;
    for (Id j = 0; j < k; ++j) {
        if (truth[j].id == UINT32_MAX) continue;
        ++valid;
        hits += std::find(result.begin(), result.end(), truth[j].id) != result.end();
    }
    return valid ? double(hits) / valid : double(result.empty());
}

struct Task { fs::path vectors, labels, truth, output; };

void run(const TrieBlock& index, const Data& base, const Task& task, SearchOptions opt,
         Id threads, const Ids& widths) {
    const auto queries = load(task.vectors, task.labels, true);
    const size_t n = queries.labels.size();
    if (queries.dim != base.dim) throw std::runtime_error("query and base dimensions differ");
    std::ifstream file(task.truth, std::ios::binary);
    if (!file || fs::file_size(task.truth) % (n * sizeof(Neighbor)) != 0)
        throw std::runtime_error("invalid ground truth in " + task.truth.string());
    const size_t stride = fs::file_size(task.truth) / (n * sizeof(Neighbor));
    if (stride < opt.k) throw std::runtime_error("ground truth contains fewer than K neighbors");
    std::vector<Neighbor> truth(n * stride);
    read_bytes(file, truth.data(), truth.size() * sizeof(Neighbor));
    for (const auto& nn : truth)
        if (nn.id != UINT32_MAX && nn.id >= base.labels.size())
            throw std::runtime_error("ground truth point ID out of bounds");
    const auto& dir = task.output;
    fs::create_directories(dir);
    std::ofstream summary(dir / "search_time_summary.csv"), details(dir / "query_details_repeat1.csv");
    summary.exceptions(std::ios::failbit | std::ios::badbit);
    details.exceptions(std::ios::failbit | std::ios::badbit);
    summary << "Lsearch,Average_Efs,Average_Time_ms,Average_Recall,Average_EntryGroupSearchTime_ms,"
               "Average_EntryPointSetupTime_ms,Average_BlockAuthorizationTime_ms,Average_GraphSearchTime_ms,"
               "Average_ResidualTime_ms,Average_RegularEdgesScanned,Average_FreeEdgesScanned,"
               "Average_SpecialIntraEdgesScanned,Average_SpecialInterEdgesScanned,Average_TotalEdgesScanned,"
               "Average_NodesVisited,Average_TotalDistanceCalcs,Average_EntryPointDistanceCalcs,"
               "Average_GraphSearchDistanceCalcs,QPS,Average_NodesExpanded\n";
    details << "Repeat,Lsearch,QueryID,Time_ms,Recall,EntryGroupCount,SpecialFreeBlockCount,"
               "SpecialBlockSeedPoints,ResidualPMSCount,Promotions,"
               "RegularEdgesScanned,SpecialIntraEdgesScanned,SpecialInterEdgesScanned,"
               "EntryPointDistanceCalcs,GraphSearchDistanceCalcs,ResultIDs\n";
    std::cout << task.vectors << " queries=" << n << " output=" << dir << std::endl;
    for (Id l : widths) {
        opt.capacity = l;
        std::vector<Stats> stats(n);
        const auto start = Clock::now();
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (size_t i = 0; i < n; ++i) {
            auto params = opt;
            params.seed += i;
            stats[i] = index.search(queries.row(i), queries.labels[i], params);
        }
        // Report wall time for the full batch. Ground truth is used only after timing.
        const double ms = elapsed(start);
        double score = 0, entry = 0, setup = 0, cover = 0, graph = 0, residual = 0;
        double regular = 0, intra = 0, inter = 0, initial = 0, visited = 0, expanded = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto& s = stats[i];
            const double r = recall(s.result, truth.data() + i * stride, opt.k);
            score += r;
            entry += s.entry_ms;
            setup += s.setup_ms;
            cover += s.cover_ms;
            graph += s.graph_ms;
            residual += s.total_ms - s.entry_ms - s.setup_ms - s.cover_ms - s.graph_ms;
            regular += s.regular;
            intra += s.intra;
            inter += s.inter;
            initial += s.entry_calcs;
            visited += s.graph_calcs;
            expanded += s.expanded;
            details << "0," << l << ',' << i << ',' << s.total_ms << ',' << r << ',' << s.entries
                    << ',' << s.authorized << ',' << s.seeds << ',' << s.residual << ',' << s.promotions
                    << ',' << s.regular << ',' << s.intra << ',' << s.inter << ',' << s.entry_calcs
                    << ',' << s.graph_calcs << ',';
            for (size_t j = 0; j < s.result.size(); ++j)
                details << (j ? " " : "") << s.result[j];
            details << '\n';
        }
        summary << l << ",0," << ms << ',' << score/n << ',' << entry/n << ',' << setup/n << ','
                << cover/n << ',' << graph/n << ',' << residual/n << ',' << regular/n << ','
                << (intra+inter)/n << ',' << intra/n << ',' << inter/n << ',' << (regular+intra+inter)/n
                << ',' << visited/n << ',' << (initial+visited)/n << ',' << initial/n << ',' << visited/n
                << ',' << n * 1000 / ms << ',' << expanded/n << std::endl;
        std::cout << "Lsearch=" << l << " batch_ms=" << ms << " Recall@" << opt.k << "=" << score/n << std::endl;
    }
    details.close();
    summary.close();
}
} // namespace
} // namespace pang

int main(int argc, char** argv) try {
    using namespace pang;
    BuildOptions build;
    SearchOptions search;
    Id threads = 1, gpu = 0;
    Ids widths;
    std::vector<Task> tasks;
    std::map<std::string, Id*> numeric{
        {"--tau",&build.tau}, {"--M",&build.degree}, {"--delta",&build.delta},
        {"--kappa",&build.kappa}, {"--Lbuild",&build.construction_list},
        {"--inter_ef",&build.inter_ef}, {"--build_threads",&build.threads},
        {"--gpu",&gpu}, {"--streams",&build.streams}, {"--warps",&build.warps},
        {"--iterations",&build.iterations}, {"--batch_points",&build.batch_points},
        {"--K",&search.k}, {"--sigma",&search.sigma}, {"--seed",&search.seed},
        {"--threads",&threads}, {"--block_seeds",&search.block_seeds},
        {"--frontier_keep",&search.frontier_keep}, {"--child_keep",&search.child_keep},
        {"--preexpand",&search.preexpand}, {"--intra_cap",&search.intra_cap}
    };
    if (argc < 3) throw std::runtime_error("run via python3 run.py CONFIG.json");
    for (int i = 3; i < argc;) {
        const std::string key = argv[i++];
        if (i == argc) throw std::runtime_error("missing value for " + key);
        if (key == "--task" && argc-i >= 4) {
            tasks.push_back({argv[i], argv[i+1], argv[i+2], argv[i+3]});
            i += 4;
        } else if (key == "--alpha") build.alpha = std::stof(argv[i++]);
        else {
            std::string arg = argv[i++];
            Id value;
            auto end = arg.data() + arg.size();
            auto parsed = std::from_chars(arg.data(), end, value);
            if (parsed.ec != std::errc{} || parsed.ptr != end)
                throw std::runtime_error("invalid value for " + key);
            if (key == "--Lsearch") widths.push_back(value);
            else if (numeric.count(key)) *numeric.at(key) = value;
            else throw std::runtime_error("unknown option " + key);
        }
    }
    if (tasks.empty() || widths.empty() || !threads || !search.k || !search.sigma ||
        *std::min_element(widths.begin(), widths.end()) < search.k)
        throw std::runtime_error("require queries, positive threads, sigma, K and Lsearch >= K");
    build.gpu = gpu;
    const auto base = load(argv[1], argv[2]);
    std::cout << "points=" << base.labels.size() << " dim=" << base.dim << " tau=" << build.tau
              << " M=" << build.degree << " kappa=" << build.kappa << " K=" << search.k
              << " sigma=" << search.sigma << " threads=" << threads << std::endl;
    const TrieBlock index(base, build);
    for (const auto& task : tasks) run(index, base, task, search, threads, widths);
} catch (const std::exception& e) {
    std::cerr << "PANG: " << e.what() << '\n';
    return 1;
}
