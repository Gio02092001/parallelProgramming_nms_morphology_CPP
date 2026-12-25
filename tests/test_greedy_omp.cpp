#include "exact.hpp"
#include "nms/greedy_omp.hpp"

/// Compares the parallel version of greedy NMS with the sequential one.
/// @return 0 if all checks passed, 1 otherwise
int main() {
    check_exact(greedy_omp_soa);
    return check_status();
}
