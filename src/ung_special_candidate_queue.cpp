#include "ung_special_candidate_queue.h"

#include <algorithm>
#include <limits>

namespace pang
{

namespace
{
uint64_t candidate_state_key(Id id, uint8_t activation_level)
{
   return (static_cast<uint64_t>(activation_level) << 32) |
          static_cast<uint64_t>(id);
}
} // namespace

bool SpecialCandidateQueue::ResultHeapCompare::operator()(uint32_t a, uint32_t b) const
{
   return special_candidate_less((*slots)[a].candidate, (*slots)[b].candidate);
}

bool SpecialCandidateQueue::ExpansionHeapCompare::operator()(uint32_t a, uint32_t b) const
{
   return special_candidate_expansion_less((*slots)[b].candidate, (*slots)[a].candidate);
}

void SpecialCandidateQueue::reset(size_t capacity)
{
   capacity_ = capacity;

   slots_.clear();
   result_heap_.clear();
   expansion_heap_.clear();
   active_result_by_point_.clear();
   active_slot_by_state_.clear();
   base_disabled_points_.clear();
   result_heap_.reserve(capacity_);
}

void SpecialCandidateQueue::add_slot(const SpecialSearchCandidate &candidate,
                                     bool add_result_point)
{
   if (candidate.free())
   {
      base_disabled_points_.insert(candidate.id);
      const auto base = active_slot_by_state_.find(candidate_state_key(candidate.id, 0));
      if (base != active_slot_by_state_.end())
         slots_[base->second].active = false;
   }
   const uint32_t token = static_cast<uint32_t>(slots_.size());
   slots_.push_back(Slot{candidate, true, false});
   active_slot_by_state_[candidate_state_key(candidate.id,
                                              candidate.activation_level)] = token;

   if (add_result_point)
   {
      active_result_by_point_[candidate.id] = token;
      result_heap_.push_back(token);
      std::push_heap(result_heap_.begin(), result_heap_.end(),
                     ResultHeapCompare{&slots_});
   }

   expansion_heap_.push_back(token);
   std::push_heap(expansion_heap_.begin(), expansion_heap_.end(),
                  ExpansionHeapCompare{&slots_});
}

bool SpecialCandidateQueue::point_is_active(Id id) const
{
   return active_result_by_point_.find(id) != active_result_by_point_.end();
}

void SpecialCandidateQueue::initialize(std::vector<SpecialSearchCandidate> candidates)
{
   if (capacity_ == 0)
      return;
   std::unordered_map<uint64_t, size_t> unique_index;
   std::vector<SpecialSearchCandidate> unique_candidates;
   unique_candidates.reserve(candidates.size());
   for (const SpecialSearchCandidate &candidate : candidates)
   {
      const auto inserted = unique_index.emplace(
          candidate_state_key(candidate.id, candidate.activation_level),
          unique_candidates.size());
      if (inserted.second)
      {
         unique_candidates.push_back(candidate);
         continue;
      }
      SpecialSearchCandidate &existing = unique_candidates[inserted.first->second];
      existing.distance = std::min(existing.distance, candidate.distance);
   }
   candidates.swap(unique_candidates);
   std::sort(candidates.begin(), candidates.end(), special_candidate_less);
   std::unordered_map<Id, uint8_t> retained_points;
   retained_points.reserve(std::min(capacity_, candidates.size()));
   for (const SpecialSearchCandidate &candidate : candidates)
   {
      if (retained_points.find(candidate.id) != retained_points.end())
         continue;
      if (retained_points.size() >= capacity_)
         break;
      retained_points.emplace(candidate.id, 1);
   }
   for (const SpecialSearchCandidate &candidate : candidates)
         if (candidate.free() && retained_points.count(candidate.id) != 0)
            base_disabled_points_.insert(candidate.id);
   slots_.reserve(std::max(slots_.capacity(), candidates.size()));
   for (const SpecialSearchCandidate &candidate : candidates)
   {
      if (retained_points.find(candidate.id) == retained_points.end())
         continue;
      if (!candidate.free() &&
          base_disabled_points_.count(candidate.id) != 0)
         continue;
      add_slot(candidate, !point_is_active(candidate.id));
   }
}

SpecialCandidateInsertResult SpecialCandidateQueue::insert(Id id,
                                                            float distance,
                                                            uint8_t activation_level)
{
   const SpecialSearchCandidate candidate{id, distance, activation_level};
   if (capacity_ == 0)
      return SpecialCandidateInsertResult::BoundRejected;

   if (!candidate.free() &&
       base_disabled_points_.count(id) != 0)
      return SpecialCandidateInsertResult::BoundRejected;

   const uint64_t state_key = candidate_state_key(id, activation_level);
   if (active_slot_by_state_.find(state_key) != active_slot_by_state_.end())
      return SpecialCandidateInsertResult::BoundRejected;

   if (point_is_active(id))
   {
      add_slot(candidate, false);
      return SpecialCandidateInsertResult::Inserted;
   }

   if (result_heap_.size() >= capacity_)
   {
      const uint32_t worst_token = result_heap_.front();
      if (special_candidate_less(slots_[worst_token].candidate, candidate))
         return SpecialCandidateInsertResult::BoundRejected;

      std::pop_heap(result_heap_.begin(), result_heap_.end(), ResultHeapCompare{&slots_});
      const uint32_t evicted_token = result_heap_.back();
      const SpecialSearchCandidate &evicted = slots_[evicted_token].candidate;
      active_result_by_point_.erase(evicted.id);
      result_heap_.pop_back();
   }

   add_slot(candidate, true);
   return SpecialCandidateInsertResult::Inserted;
}

void SpecialCandidateQueue::prune_expansion_heap()
{
   const ExpansionHeapCompare compare{&slots_};
   while (!expansion_heap_.empty())
   {
      const Slot &slot = slots_[expansion_heap_.front()];
      if (slot.active && !slot.expanded && point_is_active(slot.candidate.id))
         break;
      std::pop_heap(expansion_heap_.begin(), expansion_heap_.end(), compare);
      expansion_heap_.pop_back();
   }
}

bool SpecialCandidateQueue::has_unexpanded()
{
   prune_expansion_heap();
   return !expansion_heap_.empty();
}

bool SpecialCandidateQueue::pop_closest_unexpanded(SpecialSearchCandidate &candidate)
{
   prune_expansion_heap();
   if (expansion_heap_.empty())
      return false;

   const ExpansionHeapCompare compare{&slots_};
   std::pop_heap(expansion_heap_.begin(), expansion_heap_.end(), compare);
   const uint32_t token = expansion_heap_.back();
   expansion_heap_.pop_back();
   slots_[token].expanded = true;
   candidate = slots_[token].candidate;
   return true;
}

void SpecialCandidateQueue::mark_expanded_states(
    const std::vector<SpecialSearchCandidate> &states)
{
   for (const SpecialSearchCandidate &state : states)
   {
      const auto found = active_slot_by_state_.find(
          candidate_state_key(state.id, state.activation_level));
      if (found != active_slot_by_state_.end())
         slots_[found->second].expanded = true;
   }
}

std::vector<SpecialSearchCandidate> SpecialCandidateQueue::sorted_results() const
{
   std::vector<SpecialSearchCandidate> result;
   result.reserve(result_heap_.size());
   for (uint32_t token : result_heap_)
      result.push_back(slots_[token].candidate);
   std::sort(result.begin(), result.end(), special_candidate_less);
   return result;
}

size_t SpecialCandidateQueue::size() const
{
   return result_heap_.size();
}

std::vector<SpecialSearchCandidate> select_block_seed_candidates(
    const std::vector<std::vector<SpecialSearchCandidate>> &candidates_by_block,
    const std::vector<Id> &block_order,
    const std::vector<size_t> &keep_per_block,
    size_t capacity)
{
   if (capacity == 0)
      return {};

   std::vector<SpecialSearchCandidate> candidates;

   for (Id block_id : block_order)
   {
      if (block_id >= candidates_by_block.size() ||
          block_id >= keep_per_block.size())
         continue;
      const size_t keep = keep_per_block[block_id];
      if (keep == 0 || candidates_by_block[block_id].empty())
         continue;

      std::vector<SpecialSearchCandidate> block_candidates =
          candidates_by_block[block_id];
      std::sort(block_candidates.begin(), block_candidates.end(),
                special_candidate_less);
      if (block_candidates.size() > keep)
         block_candidates.resize(keep);

      candidates.insert(candidates.end(), block_candidates.begin(),
                        block_candidates.end());
   }

   // Per-block caps limit concentration before all candidates compete for
   // the shared budget. No entry is reserved for an individual block.
   std::sort(candidates.begin(), candidates.end(), special_candidate_less);
   if (candidates.size() > capacity)
      candidates.resize(capacity);
   return candidates;
}

} // namespace pang
