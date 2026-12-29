#include "pang/index.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace pang;
namespace {
void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

Ids exhaustive(const Data& base, const float* q, const Ids& labels) {
    std::vector<std::pair<float,Id>> ranked;
    for (Id p = 0; p < base.labels.size(); ++p) {
        const auto& row = base.labels[p];
        if (std::includes(row.begin(), row.end(), labels.begin(), labels.end()))
            ranked.emplace_back(base.distance(p, q), p);
    }
    std::sort(ranked.begin(), ranked.end());
    Ids ids;
    for (const auto& hit : ranked) ids.push_back(hit.second);
    return ids;
}

void verify_queries(const Data& base, const TrieBlock& index) {
    SearchOptions opt;
    opt.capacity = opt.k = base.labels.size();
    opt.sigma = 1;
    const float query[] = {0.25f, 1.f, 2.f};
    for (unsigned mask = 0; mask < 64; ++mask) {
        Ids labels;
        for (Id i = 0; i < 6; ++i)
            if (mask & (1 << i)) labels.push_back(i+1);
        const auto stats = index.search(query, labels, opt);
        const auto truth = exhaustive(base, query, labels);
        check(stats.result == truth, "full beam must recover the qualifying set in distance order");
        check(stats.entry_calcs + stats.graph_calcs == truth.size(), "visited an ineligible point");
        size_t residual = 0;
        for (Id g : index.entry_groups(labels)) {
            Id b = index.label_groups()[g].block;
            const auto& root = index.prefix_blocks()[b].root_labels;
            if (!b || !std::includes(root.begin(), root.end(), labels.begin(), labels.end())) ++residual;
        }
        check(stats.residual == residual, "PMS exclusion failed");
        check(stats.entry_calcs == residual + stats.authorized, "sigma=1 entry budget violated");
    }
}

void test_partition() {
    // With tau=2 the three {1,2,...} points form a block, while the two
    // {3,...} points are passed to the root. {1} is outside the first block.
    Data data{3, {}, {{1}, {1,2}, {1,2,4}, {1,2,5}, {3}, {3,4}, {1,3}, {1,5}}};
    for (Id i = 0; i < data.labels.size(); ++i)
        data.vectors.insert(data.vectors.end(), {float(i), 1, 2});
    BuildOptions cfg;
    cfg.tau = 2; cfg.delta = 1; cfg.kappa = 1; cfg.degree = 2; cfg.threads = 2;
    TrieBlock index(data, cfg);
    const auto& blocks = index.prefix_blocks();
    check(blocks.size() == 3, "wrong block count or threshold comparison");
    Id child = index.label_groups()[2].block;
    Id parent = index.label_groups()[1].block;
    check(child && parent && blocks[child].parent == parent, "nearest block ancestor");
    check(index.label_groups()[5].block == 0, "root residual must be unassigned");
    for (Id p : {0, 6, 7}) check(index.cross_block()[p].size() == 1, "kappa per child");
    auto s = index.search(data.row(2), {1}, {2, 8, 1});
    check(s.entries == 1 && s.residual == 0 && s.authorized == 2 && s.inter, "block-only query");
    verify_queries(data, index);

    cfg.tau = 3;
    TrieBlock merged(data, cfg);
    check(merged.prefix_blocks().size() == 2, "child mass should roll up");
    verify_queries(data, merged);
    cfg.tau = 100;
    TrieBlock unblocked(data, cfg);
    check(unblocked.prefix_blocks().size() == 1, "unexpected block");
    verify_queries(data, unblocked);
}

void test_siblings() {
    // Parent has two independent child blocks. The two LPT children
    // compete for just one regular neighbor, forcing a missing-link repair.
    Data data{3, {}, {{1}, {1}, {1}, {1,2}, {1,2}, {1,2}, {1,3}, {1,3}, {1,3}}};
    for (Id i = 0; i < data.labels.size(); ++i)
        data.vectors.insert(data.vectors.end(), {float(i), 1, 2});
    BuildOptions cfg;
    cfg.tau = 2; cfg.delta = 1; cfg.kappa = 2; cfg.threads = 2;
    TrieBlock index(data, cfg);
    check(index.prefix_blocks().size() == 4, "missing sibling block");
    bool repaired = false;
    for (Id p : {0, 1, 2}) {
        const auto& cross = index.cross_block()[p];
        check(cross.size() == 4 && std::count_if(cross.begin(), cross.end(),
              [](Id q) { return q >= 6; }) == 2, "kappa shared across children");
        for (Id q : index.level_zero()[p]) if (q >= 6) repaired = true;
    }
    check(repaired, "missing LPT child link");
    verify_queries(data, index);
    // All three terminal groups are now PMSs, and only one block seed
    // can be retained. Eligibility alone must suppress all base entries.
    Data other = data;
    for (Id p = 0; p < 3; ++p) other.labels[p] = {1, 4};
    TrieBlock siblings(other, cfg);
    auto s = siblings.search(other.row(0), {1}, {1, 1, 1});
    check(s.entries == 3 && s.authorized == 3 && !s.residual && s.entry_calcs == 3,
          "eligible PMS re-entered at level zero when its seed lost the beam");
}

void test_promotion() {
    Data data{3, {}, {{1}, {1,2}, {1,2}, {1,2}, {1,2}}};
    for (float x : {1.f, 10.f, 0.f, 3.f, 4.f})
        data.vectors.insert(data.vectors.end(), {x, 0, 0});
    BuildOptions cfg;
    cfg.tau = 3; cfg.threads = 2;
    // The terminal parent is residual. An eligible child block must
    // suppress its own PMS entries even though its parent is uncovered.
    TrieBlock index(data, cfg);
    auto r = index.search(data.row(0), {1}, {5, 5, 1});
    check(r.residual == 1 && r.authorized == 1 && r.result.size() == 5, "mixed query");
    // The residual entry evicts the distant seed from a one-point beam.
    // A regular edge then discovers point 2 and activates it at level 1.
    SearchOptions opt{1, 1, 1};
    opt.block_seeds = 1;
    auto promoted = index.search(data.row(2), {1}, opt);
    check(promoted.promotions > 0 && promoted.intra > 0 && promoted.result == Ids{2},
          "regular edge did not promote an eligible point");
    verify_queries(data, index);
}

void test_large_group() {
    Data data{3, {}, {}};
    for (Id i = 0; i < 55; ++i) {
        data.labels.push_back(i < 45 ? Ids{1, 3} : Ids{1, 3, 5});
        data.vectors.insert(data.vectors.end(), {float(i), 1, 2});
    }
    BuildOptions cfg;
    cfg.tau = 16; cfg.degree = 4; cfg.threads = 2; cfg.construction_list = 12;
    TrieBlock index(data, cfg);
    verify_queries(data, index);
    for (const auto& row : index.intra_block()) check(row.size() <= cfg.degree, "degree overflow");
    auto limited = index.search(data.row(3), {1}, {3, 4, 2});
    check(limited.result.size() == 3, "bounded search");
    bool rejected = false;
    try { index.search(data.row(0), {1}, {5, 4, 1}); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "invalid capacity accepted");
}
#ifdef PANG_TEST_CUDA
void test_pipeline() {
    // At most two of these five blocks fit in a window. The third window
    // reuses the first buffer, and padding is required for the three features.
    Data data{3, {}, {}};
    for (Id label = 1; label <= 5; ++label) {
        for (Id j = 0; j < 130 + label; ++j) {
            data.labels.push_back({label});
            data.vectors.insert(data.vectors.end(), {float(j), float(label), float(j % 11)});
        }
    }
    BuildOptions cfg;
    cfg.tau = 128; cfg.degree = 8; cfg.threads = 2;
    cfg.gpu = true; cfg.batch_points = 280; cfg.streams = 2;
    TrieBlock index(data, cfg);
    check(index.prefix_blocks().size() == 6, "GPU test partition");
    for (Id i = 0; i < data.labels.size(); ++i) {
        const auto& row = index.intra_block()[i];
        check(!row.empty() && row.size() <= cfg.degree, "GPU degree");
        for (Id j : row)
            check(j != i && data.labels[i] == data.labels.at(j), "incorrect GPU row mapping");
    }
    verify_queries(data, index);
}
#endif
} // namespace

int main(int argc, char**) try {
#ifdef PANG_TEST_CUDA
    if (argc > 1) {
        test_pipeline();
        return 0;
    }
#else
    (void)argc;
#endif
    test_partition();
    test_siblings();
    test_promotion();
    test_large_group();
    std::cout << "PANG tests passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
