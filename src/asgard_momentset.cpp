
#include "asgard_momentset.hpp"

namespace asgard
{

moments_list::moments_list() {
  moms_.reserve(8); // should rarely be exceeded
}

bool moments_list::have_all_dimension(int const dims) const {
  return std::all_of(moms_.begin(), moms_.end(),
                     [&](auto const &m)-> bool { return m.num_dims() == dims; });
}

std::vector<moment_id>
moments_list::find_as_subset_of(moments_list const &superset) const {
  std::vector<moment_id> result;
  result.reserve(moms_.size());
  for (auto const &m : moms_)
    result.push_back(superset.get_id(m));
  return result;
}

moment moments_list::max_moment() const {
  moment result(-1, -1, -1);
  for (auto const &m : moms_)
    for (int i = 0; i < max_mom_dims; i++)
      result.pows[i] = std::max(result.pows[i], m.pows[i]);
  return result;
}

int moments_list::max_moment(int dim) const {
  int result = -1;
  for (auto const &m : moms_)
    result = std::max(result, m.pows[dim]);
  return result;
}

}
