// Predicate tree and LPT from ung_special_block_trie.cpp.
// Single-layer partition and Collect from uni_nav_graph_special_blocks.cpp.
#include "pang/index.h"
#include <algorithm>
#include <stdexcept>

namespace pang {
void TrieBlock::build_trie()
{
   nodes_.push_back(Node{});
   std::vector<std::unordered_map<Id, Id>> child_maps(1);

   // Assign group IDs on first occurrence, retaining original vector IDs.
   for (Id point = 0; point < base.labels.size(); ++point)
   {
      const auto &labels = base.labels[point];
      Id current = 0;
      for (Id label : labels)
      {
         auto child_it = child_maps[current].find(label);
         if (child_it == child_maps[current].end())
         {
            if (nodes_.size() >= static_cast<size_t>(UINT32_MAX))
               throw std::overflow_error("special-block trie has too many nodes");
            const Id next = static_cast<Id>(nodes_.size());
            Node node;
            node.label = label;
            node.parent_id = current;
            nodes_.push_back(node);
            child_maps.emplace_back();
            child_maps[current].emplace(label, next);
            current = next;
         }
         else
         {
            current = child_it->second;
         }
      }
      if (!nodes_[current].terminal_group_id)
      {
         nodes_[current].terminal_group_id = groups.size();
         groups.emplace_back();
      }
      groups[nodes_[current].terminal_group_id].points.push_back(point);
   }

   for (Id node_id = 0; node_id < nodes_.size(); ++node_id)
   {
      std::vector<std::pair<Id, Id>> sorted_children(
          child_maps[node_id].begin(), child_maps[node_id].end());
      std::sort(sorted_children.begin(), sorted_children.end(),
                [](const auto &lhs, const auto &rhs) { return lhs.first < rhs.first; });
      nodes_[node_id].first_child = static_cast<uint32_t>(child_ids_.size());
      nodes_[node_id].child_count = static_cast<uint32_t>(sorted_children.size());
      for (const auto &child : sorted_children)
         child_ids_.push_back(child.second);
   }
}

Ids TrieBlock::labels_for_node(Id node_id) const
{
   std::vector<Id> labels;
   while (node_id != 0)
   {
      labels.push_back(nodes_[node_id].label);
      node_id = nodes_[node_id].parent_id;
   }
   std::reverse(labels.begin(), labels.end());
   return labels;
}

void TrieBlock::collect_special_block_members(Id root, Block &block, const Ids &node_to_block) const
{
   std::vector<Id> stack{root};
   while (!stack.empty())
   {
      const Id cur = stack.back();
      stack.pop_back();
      const Node &node = nodes_[cur];
      if (cur != root && cur < node_to_block.size() && node_to_block[cur] != 0)
      {
         block.children.push_back(node_to_block[cur]);
         continue;
      }
      if (node.terminal_group_id != 0)
      {
         block.groups.push_back(node.terminal_group_id);
      }
      for (size_t child_offset = 0; child_offset < node.child_count; ++child_offset)
         stack.push_back(child_node_id(cur, child_offset));
   }
   std::sort(block.groups.begin(), block.groups.end());
   std::sort(block.children.begin(), block.children.end());
   block.children.erase(std::unique(block.children.begin(), block.children.end()),
                               block.children.end());
}

void TrieBlock::partition()
{
   build_trie();
   // terminal_successor_pairs, LPT links as defined in Section 3.1.
   std::vector<Id> nearest_terminal(nodes_.size(), 0);
   for (Id node_id = 1; node_id < nodes_.size(); ++node_id)
   {
      const Node &trie_node = nodes_[node_id];
      const Id parent_terminal = nearest_terminal[trie_node.parent_id];
      if (trie_node.terminal_group_id == 0)
      {
         nearest_terminal[node_id] = parent_terminal;
         continue;
      }

      if (parent_terminal != 0)
      {
         groups[parent_terminal].children.push_back(trie_node.terminal_group_id);
         groups[trie_node.terminal_group_id].parent = parent_terminal;
      }
      nearest_terminal[node_id] = trie_node.terminal_group_id;
   }

   // Algorithm 3. Children have higher IDs, so reverse order is bottom-up.
   const Id threshold = config.tau;
   descent_.resize(nodes_.size());
   std::vector<Id> uncovered_points(nodes_.size(), 0);
   std::vector<Id> node_to_block(nodes_.size(), 0);
   for (size_t reverse_idx = nodes_.size(); reverse_idx > 0; --reverse_idx)
   {
      const auto idx = static_cast<Id>(reverse_idx - 1);
      const Node &node = nodes_[idx];
      descent_[idx] = (!node.terminal_group_id && node.child_count == 1)
                          ? descent_[child_node_id(idx, 0)] : idx;
      Id uncovered = groups[node.terminal_group_id].points.size();
      for (size_t child_offset = 0; child_offset < node.child_count; ++child_offset)
         uncovered += uncovered_points[
             child_node_id(idx, child_offset)];
      uncovered_points[idx] = uncovered;
      if (idx == 0 || uncovered <= threshold)
         continue;

      Block block;
      block.root_labels = labels_for_node(idx);
      collect_special_block_members(idx, block, node_to_block);
      const Id bid = blocks.size();
      for (Id child : block.children) blocks[child].parent = bid;
      for (Id g : block.groups)
      {
         groups[g].block = bid;
         for (Id p : groups[g].points) owner[p] = bid;
      }
      blocks.push_back(std::move(block));
      node_to_block[idx] = bid;
      uncovered_points[idx] = 0;
   }
   // Materialize the two traversal directions for each posting. For a
   // one-label query a terminal posting now needs no random tree access.
   for (Id i = 1; i < nodes_.size(); ++i) {
      const Id head = descent_[i];
      label_postings_[nodes_[i].label].push_back(
          {nodes_[i].parent_id, head, nodes_[head].terminal_group_id});
   }
}

// Section 4.1. Follow I(max Lq), verify ancestors, then stop at the first
// terminal on each branch. descent_ skips unary, nonterminal chains only.
Ids TrieBlock::entry_groups(const Ids &query) const
{
   Ids entries;
   if (query.empty())
   {
      for (Id g = 1; g < groups.size(); ++g)
         if (!groups[g].parent) entries.push_back(g);
      return entries;
   }
   const auto posting_it = label_postings_.find(query.back());
   if (posting_it == label_postings_.end())
      return entries;
   // Strictly increasing paths contain the pivot label at most once. Nodes in
   // one pivot posting are therefore incomparable and their subtrees cannot
   // overlap, so a visited array proportional to the full index is unnecessary.
   thread_local Ids queue;
   queue.clear();
   if (queue.capacity() < posting_it->second.size())
      queue.reserve(posting_it->second.size());
   entries.reserve(posting_it->second.size());
   for (const Posting& pivot : posting_it->second)
   {
      Id current = pivot.parent;
      bool matches = true;
      for (size_t reverse_idx = query.size() - 1; reverse_idx > 0; --reverse_idx)
      {
         const Id required = query[reverse_idx - 1];
         while (current != 0 && nodes_[current].label > required)
         {
            current = nodes_[current].parent_id;
         }
         if (current == 0 || nodes_[current].label != required)
         {
            matches = false;
            break;
         }
         current = nodes_[current].parent_id;
      }
      if (!matches)
         continue;
      if (pivot.terminal) entries.push_back(pivot.terminal);
      else queue.push_back(pivot.branch);
   }
   for (size_t head = 0; head < queue.size(); ++head)
   {
      const auto &trie_node = nodes_[queue[head]];
      if (trie_node.terminal_group_id != 0)
      {
         entries.push_back(trie_node.terminal_group_id);
         continue;
      }
      for (size_t child_offset = 0; child_offset < trie_node.child_count; ++child_offset)
      {
         const Id child = child_ids_[static_cast<size_t>(trie_node.first_child) + child_offset];
         queue.push_back(descent_[child]);
      }
   }
   return entries;
}
} // namespace pang
