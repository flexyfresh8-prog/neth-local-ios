/* Minimal lapack.h for the Linux CPU check: names only, so the templates'
   forwarded arguments always match. The symbols come from liblapack. */
#ifndef MLX_LINUX_CHECK_LAPACK_H
#define MLX_LINUX_CHECK_LAPACK_H
#ifdef __cplusplus
extern "C" {
#endif
#define MLXCHK_DECL(name) void name(...);
MLXCHK_DECL(sgeqrf_) MLXCHK_DECL(dgeqrf_)
MLXCHK_DECL(sorgqr_) MLXCHK_DECL(dorgqr_)
MLXCHK_DECL(ssyevd_) MLXCHK_DECL(dsyevd_)
MLXCHK_DECL(spotrf_) MLXCHK_DECL(dpotrf_)
MLXCHK_DECL(sgetrf_) MLXCHK_DECL(dgetrf_)
MLXCHK_DECL(sgetri_) MLXCHK_DECL(dgetri_)
MLXCHK_DECL(strtri_) MLXCHK_DECL(dtrtri_)
MLXCHK_DECL(cheevd_) MLXCHK_DECL(zheevd_)
MLXCHK_DECL(sgeev_) MLXCHK_DECL(dgeev_) MLXCHK_DECL(cgeev_) MLXCHK_DECL(zgeev_)
MLXCHK_DECL(sgesdd_) MLXCHK_DECL(dgesdd_) MLXCHK_DECL(cgesdd_) MLXCHK_DECL(zgesdd_)
#ifdef __cplusplus
}
#endif
#endif
