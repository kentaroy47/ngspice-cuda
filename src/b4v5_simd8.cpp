/*
 * Tier L1-B2: 8-Wide AVX-512 FP64 Structure-of-Arrays (SoA) BSIM4v5 Load Engine
 *
 * Exact IEEE-754 FP64 implementation of BSIM4.5.0 (mobMod=0, capMod=2, dioMod=1,
 * tempMod<2, rgateMod=0, trnqsMod=0, acnqsMod=0, igcMod<=1) executing 8 MOSFETs
 * simultaneously in 512-bit ZMM registers with inline AVX-512 FP64 exp/log
 * (<=2-4 ULP, zero external libmvec dependency).
 *
 * Covers SKY130 (rbodyMod=1, rdsMod=0, igcMod=0, igbMod=0) and general BSIM4.5
 * PDK parameter sets (rbodyMod=0/1, rdsMod=0/1, igcMod=0/1, igbMod=0/1).
 * Any unsupported model mode or tail < 8 falls back seamlessly to BSIM4v5LoadOMP.
 *
 * Environment variables:
 *   NGSPICE_BSIM4_SIMD8=1        (default 1 on AVX-512F hosts; 0 disables)
 *   NGSPICE_BSIM4_SIMD8_VERIFY=1 (runs scalar vs SIMD8 exact diff on first 3 tran iters)
 */

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <unordered_map>

#ifdef USE_OMP
#include <omp.h>
#endif

extern "C" {
#include "ngspice/ngspice.h"
#include "ngspice/cktdefs.h"
#include "bsim4v5def.h"
#include "ngspice/trandefs.h"
#include "ngspice/const.h"
#include "ngspice/sperror.h"
#include "ngspice/devdefs.h"
#include "ngspice/suffix.h"

extern int BSIM4v5LoadOMP(BSIM4v5instance *here, CKTcircuit *ckt);
int BSIM4v5_simd8_load_omp_only(GENmodel *inModel, CKTcircuit *ckt);
int BSIM4v5_simd8_load_and_gather(GENmodel *inModel, CKTcircuit *ckt,
                                  void (*post_omp_fn)(void *), void *post_omp_ctx);
}

#if defined(__AVX512F__) && defined(USE_OMP)
#include <immintrin.h>

#define MAX_EXP       5.834617425e14
#define MIN_EXP       1.713908431e-15
#define EXP_THRESHOLD 34.0
#define EPSSI         1.03594e-10
#define Charge_q      1.60219e-19
#define DELTA_1       0.02
#define DELTA_3       0.02
#define DELTA_4       0.02

namespace {

/* Inline AVX-512 FP64 exp(x): |x| <= 700, max err <= 2 ULP (4.3e-16), ZERO calls, ZERO ZMM clobbers! */
static inline __m512d avx512_exp_pd(__m512d x) {
    const __m512d inv_ln2 = _mm512_set1_pd(1.44269504088896340736);
    const __m512d ln2_h   = _mm512_set1_pd(0.693147180369123816490);
    const __m512d ln2_l   = _mm512_set1_pd(1.90821492927058770002e-10);
    __m512d k = _mm512_roundscale_pd(_mm512_mul_pd(x, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512d r = _mm512_fnmadd_pd(k, ln2_h, x);
    r = _mm512_fnmadd_pd(k, ln2_l, r);

    const __m512d c1  = _mm512_set1_pd(1.0);
    const __m512d c2  = _mm512_set1_pd(0.5);
    const __m512d c3  = _mm512_set1_pd(1.66666666666666657415e-01);
    const __m512d c4  = _mm512_set1_pd(4.16666666666666643537e-02);
    const __m512d c5  = _mm512_set1_pd(8.33333333333333321769e-03);
    const __m512d c6  = _mm512_set1_pd(1.38888888888888894189e-03);
    const __m512d c7  = _mm512_set1_pd(1.98412698412698412529e-04);
    const __m512d c8  = _mm512_set1_pd(2.48015873015873015661e-05);
    const __m512d c9  = _mm512_set1_pd(2.75573192239858925107e-06);
    const __m512d c10 = _mm512_set1_pd(2.75573192239858882749e-07);
    const __m512d c11 = _mm512_set1_pd(2.50521083854417202248e-08);
    const __m512d c12 = _mm512_set1_pd(2.08767569878681001873e-09);
    const __m512d c13 = _mm512_set1_pd(1.60590438368216133409e-10);

    __m512d r2  = _mm512_mul_pd(r, r);
    __m512d r4  = _mm512_mul_pd(r2, r2);
    __m512d r8  = _mm512_mul_pd(r4, r4);
    __m512d p01 = _mm512_fmadd_pd(c1, r, c1);
    __m512d p23 = _mm512_fmadd_pd(c3, r, c2);
    __m512d p45 = _mm512_fmadd_pd(c5, r, c4);
    __m512d p67 = _mm512_fmadd_pd(c7, r, c6);
    __m512d p89 = _mm512_fmadd_pd(c9, r, c8);
    __m512d pAB = _mm512_fmadd_pd(c11, r, c10);
    __m512d pCD = _mm512_fmadd_pd(c13, r, c12);
    __m512d p03 = _mm512_fmadd_pd(p23, r2, p01);
    __m512d p47 = _mm512_fmadd_pd(p67, r2, p45);
    __m512d p8B = _mm512_fmadd_pd(pAB, r2, p89);
    __m512d p07 = _mm512_fmadd_pd(p47, r4, p03);
    __m512d p8D = _mm512_fmadd_pd(pCD, r4, p8B);
    __m512d p   = _mm512_fmadd_pd(p8D, r8, p07);
    return _mm512_scalef_pd(p, k);
}

/* Inline AVX-512 FP64 log(x): finite x > 0, max err <= 4 ULP (6.3e-16), ZERO calls, ZERO ZMM clobbers! */
static inline __m512d avx512_log_pd(__m512d x) {
    const __m512d sqrt2 = _mm512_set1_pd(1.41421356237309504880);
    const __m512d one   = _mm512_set1_pd(1.0);
    const __m512d half  = _mm512_set1_pd(0.5);
    const __m512d ln2_h = _mm512_set1_pd(0.693147180369123816490);
    const __m512d ln2_l = _mm512_set1_pd(1.90821492927058770002e-10);

    __m512d e = _mm512_getexp_pd(x);
    __m512d m = _mm512_getmant_pd(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
    __mmask8 m_hi = _mm512_cmp_pd_mask(m, sqrt2, _CMP_GT_OQ);
    m = _mm512_mask_mul_pd(m, m_hi, m, half);
    e = _mm512_mask_add_pd(e, m_hi, e, one);

    __m512d f  = _mm512_div_pd(_mm512_sub_pd(m, one), _mm512_add_pd(m, one));
    __m512d s  = _mm512_mul_pd(f, f);
    __m512d s2 = _mm512_mul_pd(s, s);
    __m512d s4 = _mm512_mul_pd(s2, s2);
    __m512d s8 = _mm512_mul_pd(s4, s4);

    const __m512d a0 = _mm512_set1_pd(2.0);
    const __m512d a1 = _mm512_set1_pd(2.0 / 3.0);
    const __m512d a2 = _mm512_set1_pd(2.0 / 5.0);
    const __m512d a3 = _mm512_set1_pd(2.0 / 7.0);
    const __m512d a4 = _mm512_set1_pd(2.0 / 9.0);
    const __m512d a5 = _mm512_set1_pd(2.0 / 11.0);
    const __m512d a6 = _mm512_set1_pd(2.0 / 13.0);
    const __m512d a7 = _mm512_set1_pd(2.0 / 15.0);
    const __m512d a8 = _mm512_set1_pd(2.0 / 17.0);
    const __m512d a9 = _mm512_set1_pd(2.0 / 19.0);

    __m512d q01 = _mm512_fmadd_pd(a1, s, a0);
    __m512d q23 = _mm512_fmadd_pd(a3, s, a2);
    __m512d q45 = _mm512_fmadd_pd(a5, s, a4);
    __m512d q67 = _mm512_fmadd_pd(a7, s, a6);
    __m512d q89 = _mm512_fmadd_pd(a9, s, a8);
    __m512d q03 = _mm512_fmadd_pd(q23, s2, q01);
    __m512d q47 = _mm512_fmadd_pd(q67, s2, q45);
    __m512d q07 = _mm512_fmadd_pd(q47, s4, q03);
    __m512d lnm = _mm512_mul_pd(f, _mm512_fmadd_pd(q89, s8, q07));
    return _mm512_fmadd_pd(e, ln2_h, _mm512_fmadd_pd(e, ln2_l, lnm));
}

/* Inline exact SPICE voltage limiters (exact match to devsup.c:21-151, ZERO hot calls!) */
static inline double fast_limvds(double vnew, double vold) {
    if (vold >= 3.5) {
        if (vnew > vold) {
            double lim = 3.0 * vold + 2.0;
            if (vnew > lim) vnew = lim;
        } else if (vnew < 3.5) {
            if (vnew < 2.0) vnew = 2.0;
        }
    } else {
        if (vnew > vold) {
            if (vnew > 4.0) vnew = 4.0;
        } else {
            if (vnew < -0.5) vnew = -0.5;
        }
    }
    return vnew;
}

static inline double fast_fetlim(double vnew, double vold, double vto) {
    double vtsthi = std::fabs(2.0 * (vold - vto)) + 2.0;
    double vtstlo = std::fabs(vold - vto) + 1.0;
    double vtox = vto + 3.5;
    double delv = vnew - vold;
    if (vold >= vto) {
        if (vold >= vtox) {
            if (delv <= 0.0) {
                if (vnew >= vtox) {
                    if (-delv > vtstlo) vnew = vold - vtstlo;
                } else {
                    if (vnew < vto + 2.0) vnew = vto + 2.0;
                }
            } else {
                if (delv >= vtsthi) vnew = vold + vtsthi;
            }
        } else {
            if (delv <= 0.0) {
                if (vnew < vto - 0.5) vnew = vto - 0.5;
            } else {
                if (vnew > vto + 4.0) vnew = vto + 4.0;
            }
        }
    } else {
        if (delv <= 0.0) {
            if (-delv > vtsthi) vnew = vold - vtsthi;
        } else {
            double vtemp = vto + 0.5;
            if (vnew <= vtemp) {
                if (delv > vtstlo) vnew = vold + vtstlo;
            } else {
                vnew = vtemp;
            }
        }
    }
    return vnew;
}

[[gnu::noinline, gnu::cold]]
static double fast_pnjlim_log_cold(double vnew, double vold, double vt) {
    if (vold > 0.0) {
        double arg = (vnew - vold) / vt;
        if (arg > 0.0) return vold + vt * (2.0 + std::log(arg - 2.0));
        else           return vold - vt * (2.0 + std::log(2.0 - arg));
    }
    return vt * std::log(vnew / vt);
}

static inline double fast_pnjlim(double vnew, double vold, double vt, double vcrit, int *icheck) {
    if (__builtin_expect((vnew > vcrit) && (std::fabs(vnew - vold) > (vt + vt)), 0)) {
        *icheck = 1;
        return fast_pnjlim_log_cold(vnew, vold, vt);
    }
    if (vnew < 0.0) {
        double arg = (vold > 0.0) ? (-vold - 1.0) : (2.0 * vold - 1.0);
        if (__builtin_expect(vnew < arg, 0)) {
            *icheck = 1;
            return arg;
        }
    }
    *icheck = 0;
    return vnew;
}

[[gnu::noinline, gnu::cold]]
static int ni_integrate_cold(CKTcircuit *ckt, int qcap) {
    double geq_d = 0.0, ceq_d = 0.0;
    return NIintegrate(ckt, &geq_d, &ceq_d, 0.0, qcap);
}

static inline int fast_ni_integrate(CKTcircuit *ckt, double * __restrict__ s0,
                                    const double * __restrict__ s1,
                                    const double * __restrict__ s2,
                                    int method, int order, double ag0, double ag1, double ag2,
                                    int qcap) {
    if (__builtin_expect(method == TRAPEZOIDAL, 1)) {
        if (__builtin_expect(order == 2, 1)) {
            s0[qcap + 1] = -s1[qcap + 1] * ag1 + ag0 * (s0[qcap] - s1[qcap]);
            return OK;
        } else if (order == 1) {
            s0[qcap + 1] = ag0 * s0[qcap] + ag1 * s1[qcap];
            return OK;
        }
    } else if (method == GEAR && order <= 2) {
        double c = ag0 * s0[qcap] + ag1 * s1[qcap];
        if (order == 2) c += ag2 * s2[qcap];
        s0[qcap + 1] = c;
        return OK;
    }
    return ni_integrate_cold(ckt, qcap);
}

struct v8d {
    __m512d v;
    inline v8d() = default;
    inline v8d(__m512d x) : v(x) {}
    inline v8d(double x) : v(_mm512_set1_pd(x)) {}
    static inline v8d load(const double *p) { return v8d(_mm512_load_pd(p)); }
    static inline v8d loadu(const double *p) { return v8d(_mm512_loadu_pd(p)); }
    inline void store(double *p) const { _mm512_store_pd(p, v); }
    inline void storeu(double *p) const { _mm512_storeu_pd(p, v); }
};

static inline v8d operator+(v8d a, v8d b) { return v8d(_mm512_add_pd(a.v, b.v)); }
static inline v8d operator-(v8d a, v8d b) { return v8d(_mm512_sub_pd(a.v, b.v)); }
static inline v8d operator*(v8d a, v8d b) { return v8d(_mm512_mul_pd(a.v, b.v)); }
static inline v8d operator/(v8d a, v8d b) { return v8d(_mm512_div_pd(a.v, b.v)); }
static inline v8d operator-(v8d a) { return v8d(_mm512_sub_pd(_mm512_setzero_pd(), a.v)); }
static inline v8d &operator+=(v8d &a, v8d b) { a.v = _mm512_add_pd(a.v, b.v); return a; }
static inline v8d &operator-=(v8d &a, v8d b) { a.v = _mm512_sub_pd(a.v, b.v); return a; }
static inline v8d &operator*=(v8d &a, v8d b) { a.v = _mm512_mul_pd(a.v, b.v); return a; }
static inline v8d &operator/=(v8d &a, v8d b) { a.v = _mm512_div_pd(a.v, b.v); return a; }

static inline __mmask8 operator<(v8d a, v8d b)  { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_LT_OQ); }
static inline __mmask8 operator<=(v8d a, v8d b) { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_LE_OQ); }
static inline __mmask8 operator>(v8d a, v8d b)  { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_GT_OQ); }
static inline __mmask8 operator>=(v8d a, v8d b) { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_GE_OQ); }
static inline __mmask8 operator==(v8d a, v8d b) { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_EQ_OQ); }
static inline __mmask8 operator!=(v8d a, v8d b) { return _mm512_cmp_pd_mask(a.v, b.v, _CMP_NEQ_OQ); }

static inline v8d v8_sel(__mmask8 m, v8d a_if_true, v8d b_if_false) {
    return v8d(_mm512_mask_blend_pd(m, b_if_false.v, a_if_true.v));
}
static inline v8d v8_min(v8d a, v8d b) { return v8d(_mm512_min_pd(a.v, b.v)); }
static inline v8d v8_max(v8d a, v8d b) { return v8d(_mm512_max_pd(a.v, b.v)); }
static inline v8d v8_abs(v8d a) { return v8d(_mm512_abs_pd(a.v)); }
static inline v8d v8_sqrt(v8d a) {
    /* Put constant first so x86 vmaxpd propagates NaN from a.v instead of masking it to 0.0 */
    return v8d(_mm512_sqrt_pd(_mm512_max_pd(_mm512_setzero_pd(), a.v)));
}
static inline v8d v8_exp_safe(v8d a) {
    __m512d clamped = _mm512_min_pd(_mm512_set1_pd(100.0), _mm512_max_pd(_mm512_set1_pd(-100.0), a.v));
    return v8d(avx512_exp_pd(clamped));
}
static inline v8d v8_log_safe(v8d a) {
    __m512d clamped = _mm512_max_pd(_mm512_set1_pd(1.0e-300), a.v);
    return v8d(avx512_log_pd(clamped));
}
static inline v8d v8_exp_m(__mmask8 mask, v8d a, v8d def = v8d(1.0)) {
    if (!mask) return def;
    return v8_sel(mask, v8_exp_safe(v8_sel(mask, a, v8d(0.0))), def);
}
static inline v8d v8_log_m(__mmask8 mask, v8d a, v8d def = v8d(0.0)) {
    if (!mask) return def;
    return v8_sel(mask, v8_log_safe(v8_sel(mask, a, v8d(1.0))), def);
}
static inline void v8_dexp(v8d A, v8d &B, v8d &C) {
    __mmask8 m_hi = (A > v8d(EXP_THRESHOLD));
    __mmask8 m_lo = (A < v8d(-EXP_THRESHOLD));
    __mmask8 m_act = ~(m_hi | m_lo);
    v8d e = v8_exp_m(m_act, A, v8d(1.0));
    B = v8_sel(m_hi, v8d(MAX_EXP) * (v8d(1.0) + A - v8d(EXP_THRESHOLD)),
        v8_sel(m_lo, v8d(MIN_EXP), e));
    C = v8_sel(m_hi, v8d(MAX_EXP), v8_sel(m_lo, v8d(0.0), e));
}

static inline void v8_polyDepletion(v8d phi, v8d ngate, v8d coxe, v8d Vgs,
                                    v8d &Vgs_eff, v8d &dVgs_eff_dVg) {
    __mmask8 act = (ngate > v8d(1.0e18)) & (ngate < v8d(1.0e25)) & (Vgs > phi);
    if (!act) {
        Vgs_eff = Vgs;
        dVgs_eff_dVg = v8d(1.0);
        return;
    }
    v8d T1 = v8_sel(act, v8d(1.0e6 * CHARGE * EPSSI) * ngate / (coxe * coxe), v8d(1.0));
    v8d T8 = v8_sel(act, Vgs - phi, v8d(0.0));
    v8d T4 = v8_sqrt(v8d(1.0) + v8d(2.0) * T8 / T1);
    v8d T2 = v8d(2.0) * T8 / (T4 + v8d(1.0));
    v8d T3 = v8d(0.5) * T2 * T2 / T1;
    v8d T7 = v8d(1.12) - T3 - v8d(0.05);
    v8d T6 = v8_sqrt(T7 * T7 + v8d(0.224));
    v8d T5 = v8d(1.12) - v8d(0.5) * (T7 + T6);
    Vgs_eff      = v8_sel(act, Vgs - T5, Vgs);
    dVgs_eff_dVg = v8_sel(act, v8d(1.0) - (v8d(0.5) - v8d(0.5) / T4) * (v8d(1.0) + T7 / T6), v8d(1.0));
}

/* 64-byte aligned 8-MOSFET SoA chunk */
struct alignas(64) B4v5Simd8Chunk {
    BSIM4v5instance *inst[8];
    BSIM4v5model    *mod[8];

    /* Bucket flags (uniform across all 8 lanes) */
    int rbodyMod;
    int rdsMod;
    int igcMod;
    int igbMod;
    int xpart_mode; /* 0: <0.5 (40/60), 1: ==0.5 (50/50), 2: >0.5 (0/100) */
    int pigcd_given;
    int has_gidl;
    int has_rev_tun;
    int has_dvtp0;
    int has_fprout;
    int has_pdits;
    int has_pscbe2;
    int has_isub;
    int has_poly;
    int has_a1;

    /* Integer node & state indices */
    int dNodePrime[8], gNodePrime[8], sNodePrime[8], bNodePrime[8];
    int dNode[8], sNode[8], dbNode[8], sbNode[8];
    int st_vds[8], st_vgs[8], st_vbs[8], st_vbd[8];
    int st_vdbs[8], st_vdbd[8], st_vsbs[8], st_vses[8], st_vdes[8];
    int st_qb[8], st_qg[8], st_qd[8], st_qs[8], st_qbs[8], st_qbd[8];
    int st_cqb[8], st_cqg[8], st_cqd[8], st_cqbs[8], st_cqbd[8];
    int off_flag[8];

    /* Per-lane packed SoA constants (all 64-byte aligned) */
    alignas(64) double type[8];
    alignas(64) double m[8];
    alignas(64) double nf[8];
    alignas(64) double vcrit[8];
    alignas(64) double vtm[8];
    alignas(64) double vtm0[8];
    alignas(64) double tnom[8];

    /* Diode DC constants */
    alignas(64) double Nvtms[8], Nvtmd[8];
    alignas(64) double SourceSatCurrent[8], DrainSatCurrent[8];
    alignas(64) double vjsmFwd[8], IVjsmFwd[8], vjdmFwd[8], IVjdmFwd[8];
    alignas(64) double Nvtmrs[8], Nvtmrssw[8], Nvtmrsswg[8];
    alignas(64) double vtss[8], vtsd[8], vtssws[8], vtsswd[8], vtsswgs[8], vtsswgd[8];
    alignas(64) double SjctRev[8], SswRev[8], SswgRev[8];
    alignas(64) double DjctRev[8], DswRev[8], DswgRev[8];

    /* Vbseff / Vth / n / Vgsteff constants */
    alignas(64) double vbsc[8], phi[8], sqrtPhi[8], Xdep0[8], leff[8], weff[8];
    alignas(64) double vbi[8], factor1[8], dvt2[8], dvt2w[8], dvt1[8], dvt0[8], dvt1w[8], dvt0w[8];
    alignas(64) double lpe0_term[8]; /* k1ox * (sqrt(1 + lpe0/Leff) - 1) * sqrtPhi */
    alignas(64) double kt1_eff[8];   /* kt1 + kt1l / Leff */
    alignas(64) double kt2[8];
    alignas(64) double Vth_NarrowW[8];
    alignas(64) double eta0[8], etab[8], theta0vb0[8];
    alignas(64) double Lpe_Vb[8];    /* sqrt(1 + lpeb/Leff) */
    alignas(64) double type_vth0[8], k1ox[8], k1[8], k2ox[8], k3[8], k3b[8];
    alignas(64) double toxe[8], coxe[8], toxp[8], coxp[8];
    alignas(64) double cit[8], nfactor[8], cdsc[8], cdscb[8], cdscd[8];
    alignas(64) double dvtp0[8], dvtp1[8];
    alignas(64) double vfb_phi[8], ngate[8];
    alignas(64) double mstar[8], voffcbn[8], cdep0[8];

    /* Geometry / Rds / Abulk / Mobility / Vdsat / Ids constants */
    alignas(64) double dwg[8], dwb[8];
    alignas(64) double prwg[8], prwb[8], rds0[8], rdswmin[8];
    alignas(64) double xj[8], a0[8], b0_ov_wb1[8], ags[8], keta[8];
    alignas(64) double ua[8], ub[8], uc[8], ud[8], u0temp[8], vsattemp[8];
    alignas(64) double a1[8], a2[8], delta[8];
    alignas(64) double vtfbphi2[8], fprout_sqrtL[8];
    alignas(64) double pvag[8], pclm[8], litl[8], thetaRout[8], pdiblb[8];
    alignas(64) double pditsd[8], pdits[8], pditsl[8];
    alignas(64) double pscbe1[8], pscbe2[8];
    alignas(64) double alpha_eff[8], beta0[8]; /* alpha_eff = (alpha0 + alpha1*Leff)/Leff */

    /* External Rds / GIDL / Igc / Igb constants */
    alignas(64) double vfbsd[8], vfbsdoff[8], rs0[8], rswmin[8], rd0[8], rdwmin[8];
    alignas(64) double sourceCond[8], drainCond[8];
    alignas(64) double agidl_weffCJ[8], bgidl[8], cgidl[8], egidl[8], agidl[8];
    alignas(64) double vfbzb[8];
    alignas(64) double nigc[8], Aechvb[8], Bechvb[8], aigc[8], bigc[8], cigc[8], pigcd[8];
    alignas(64) double AechvbEdge[8], BechvbEdge[8], aigsd[8], bigsd[8], cigsd[8];
    alignas(64) double nigbacc[8], nigbinv[8], eigbinv[8], ToxRatio[8];
    alignas(64) double aigbacc[8], bigbacc[8], cigbacc[8];
    alignas(64) double aigbinv[8], bigbinv[8], cigbinv[8];

    /* C-V (capMod=2) + Junction C-V + Overlap C-V + rbodyMod constants */
    alignas(64) double CoxWL[8]; /* coxe * weffCV * leffCV * nf */
    alignas(64) double noff[8], voffcv[8], acde[8], ldeb[8], moin[8], abulkCVfactor[8];
    alignas(64) double czbs[8], czbssw[8], czbsswg[8], czbd[8], czbdsw[8], czbdswg[8];
    alignas(64) double MJS[8], MJSWS[8], MJSWGS[8], MJD[8], MJSWD[8], MJSWGD[8];
    alignas(64) double PhiBS[8], PhiBSWS[8], PhiBSWGS[8], PhiBD[8], PhiBSWD[8], PhiBSWGD[8];
    alignas(64) double cgdo_p[8], cgso_p[8], cgbo_p[8];
    alignas(64) double weffCV_cgdl[8], ckappad[8], weffCV_cgsl[8], ckappas[8];
    alignas(64) double grbpd[8], grbps[8], grbpb[8], grbdb[8], grbsb[8];

    /* v0.9: 8-MOS chunk-level exact-convTest-safe & charge-conserving device bypass state */
    double last_time, last_delta, last_ag0, last_ag1, last_ag2, last_gmin;
    const double *last_s0, *last_s1;
    int last_order, last_method, last_valid;
    alignas(64) double last_dv_max[8];
};

struct B4v5Simd8Plan {
    CKTcircuit *cached_ckt = nullptr;
    double cached_temp = -1.0e30;
    unsigned long long cached_gen = 0;
    BSIM4v5model *head_model = nullptr;
    BSIM4v5instance *first_inst = nullptr;
    int inst_count = 0;
    std::vector<B4v5Simd8Chunk *> chunks;
    std::vector<BSIM4v5instance *> fallback;

    void clear() {
        for (auto *c : chunks) std::free(c);
        chunks.clear();
        fallback.clear();
        cached_ckt = nullptr;
        cached_temp = -1.0e30;
        cached_gen = 0;
        head_model = nullptr;
        first_inst = nullptr;
        inst_count = 0;
    }
    ~B4v5Simd8Plan() { clear(); }
};

static B4v5Simd8Plan &b4v5_get_plan() {
    static B4v5Simd8Plan plan;
    return plan;
}
#define g_plan (b4v5_get_plan())
static unsigned long long g_simd8_env_gen = 0;
static int g_simd8_en = -1;
static int g_simd8_verify = -1;
static int g_simd8_verify_cnt = 0;
static int g_b4v5_bypass_en = -1;
static double g_b4v5_bypass_vtol = 1.0e-7;

static void b4v5_simd8_init_env() {
    unsigned long long cur_gen = ngspice_ckt_cache_gen();
    if (g_simd8_en >= 0 && g_simd8_env_gen == cur_gen) return;
    g_simd8_env_gen = cur_gen;
    const char *e = std::getenv("NGSPICE_BSIM4_SIMD8");
    g_simd8_en = (e && e[0] == '0') ? 0 : 1;
    const char *ev = std::getenv("NGSPICE_BSIM4_SIMD8_VERIFY");
    g_simd8_verify = (ev && ev[0] != '\0' && ev[0] != '0') ? 1 : 0;
    const char *eb = std::getenv("NGSPICE_BSIM4_BYPASS");
    g_b4v5_bypass_en = (eb && eb[0] == '0') ? 0 : 1;
    g_b4v5_bypass_vtol = 1.0e-7;
    const char *ebv = std::getenv("NGSPICE_BSIM4_BYPASS_VTOL");
    if (ebv && ebv[0] != '\0') g_b4v5_bypass_vtol = std::atof(ebv);
}

static bool is_eligible(BSIM4v5instance *h, BSIM4v5model *m) {
    if (m->BSIM4v5mobMod != 0) return false;
    if (m->BSIM4v5capMod != 2) return false;
    if (m->BSIM4v5dioMod != 1) return false;
    if (m->BSIM4v5tempMod >= 2) return false;
    if (h->BSIM4v5rgateMod != 0) return false;
    if (h->BSIM4v5trnqsMod != 0 || h->BSIM4v5acnqsMod != 0) return false;
    if (m->BSIM4v5lambdaGiven && m->BSIM4v5lambda > 0.0) return false;
    if (m->BSIM4v5vtlGiven && m->BSIM4v5vtl > 0.0) return false;
    if (m->BSIM4v5igcMod < 0 || m->BSIM4v5igcMod > 1) return false;
    if (m->BSIM4v5xpart < 0.0) return false;
    return true;
}

static int bucket_key(BSIM4v5instance *h, BSIM4v5model *m) {
    int xp = (m->BSIM4v5xpart > 0.5) ? 2 : ((m->BSIM4v5xpart < 0.5) ? 0 : 1);
    int k = (h->BSIM4v5rbodyMod ? 1 : 0)
          | ((m->BSIM4v5rdsMod ? 1 : 0) << 1)
          | ((m->BSIM4v5igcMod ? 1 : 0) << 2)
          | ((m->BSIM4v5igbMod ? 1 : 0) << 3)
          | (xp << 4)
          | ((m->BSIM4v5pigcdGiven ? 1 : 0) << 6);
    return k;
}

static void build_plan(BSIM4v5model *head, CKTcircuit *ckt, unsigned long long gen) {
    g_plan.clear();
    if (!head || !head->BSIM4v5InstanceArray || head->BSIM4v5InstCount <= 0) return;

    g_plan.cached_ckt = ckt;
    g_plan.cached_temp = ckt ? ckt->CKTtemp : -1.0e30;
    g_plan.cached_gen = gen;
    g_plan.head_model = head;
    g_plan.first_inst = head->BSIM4v5InstanceArray[0];
    g_plan.inst_count = head->BSIM4v5InstCount;

    std::unordered_map<int, std::vector<BSIM4v5instance *>> buckets;
    for (int i = 0; i < head->BSIM4v5InstCount; ++i) {
        BSIM4v5instance *h = head->BSIM4v5InstanceArray[i];
        BSIM4v5model *m = BSIM4v5modPtr(h);
        if (is_eligible(h, m)) {
            buckets[bucket_key(h, m)].push_back(h);
        } else {
            g_plan.fallback.push_back(h);
        }
    }

    for (auto &kv : buckets) {
        auto &vec = kv.second;
        /* v0.9: Stable-sort MOSFETs within each bucket by (gNodePrime, dNodePrime, sNodePrime, bNodePrime)
         * so transistors sharing a gate/clock/control net pack into the same 8-MOS SIMD chunk
         * deterministically across C++ stdlibs, improving L1 cache locality & bypass coherence. */
        std::stable_sort(vec.begin(), vec.end(), [](const BSIM4v5instance *a, const BSIM4v5instance *b) {
            if (a->BSIM4v5gNodePrime != b->BSIM4v5gNodePrime)
                return a->BSIM4v5gNodePrime < b->BSIM4v5gNodePrime;
            if (a->BSIM4v5dNodePrime != b->BSIM4v5dNodePrime)
                return a->BSIM4v5dNodePrime < b->BSIM4v5dNodePrime;
            if (a->BSIM4v5sNodePrime != b->BSIM4v5sNodePrime)
                return a->BSIM4v5sNodePrime < b->BSIM4v5sNodePrime;
            return a->BSIM4v5bNodePrime < b->BSIM4v5bNodePrime;
        });
        size_t n = vec.size();
        size_t n8 = (n / 8) * 8;
        for (size_t base = 0; base < n8; base += 8) {
            void *mem = nullptr;
            if (posix_memalign(&mem, 64, sizeof(B4v5Simd8Chunk)) != 0 || !mem) continue;
            B4v5Simd8Chunk *c = static_cast<B4v5Simd8Chunk *>(mem);
            std::memset(c, 0, sizeof(B4v5Simd8Chunk));

            BSIM4v5instance *h0 = vec[base];
            BSIM4v5model *m0 = BSIM4v5modPtr(h0);
            c->rbodyMod    = h0->BSIM4v5rbodyMod ? 1 : 0;
            c->rdsMod      = m0->BSIM4v5rdsMod ? 1 : 0;
            c->igcMod      = m0->BSIM4v5igcMod ? 1 : 0;
            c->igbMod      = m0->BSIM4v5igbMod ? 1 : 0;
            c->xpart_mode  = (m0->BSIM4v5xpart > 0.5) ? 2 : ((m0->BSIM4v5xpart < 0.5) ? 0 : 1);
            c->pigcd_given = m0->BSIM4v5pigcdGiven ? 1 : 0;

            for (int l = 0; l < 8; ++l) {
                BSIM4v5instance *h = vec[base + l];
                BSIM4v5model *m = BSIM4v5modPtr(h);
                struct bsim4v5SizeDependParam *p = h->pParam;

                c->inst[l] = h;
                c->mod[l]  = m;
                c->dNodePrime[l] = h->BSIM4v5dNodePrime;
                c->gNodePrime[l] = h->BSIM4v5gNodePrime;
                c->sNodePrime[l] = h->BSIM4v5sNodePrime;
                c->bNodePrime[l] = h->BSIM4v5bNodePrime;
                c->dNode[l]      = h->BSIM4v5dNode;
                c->sNode[l]      = h->BSIM4v5sNode;
                c->dbNode[l]     = h->BSIM4v5dbNode;
                c->sbNode[l]     = h->BSIM4v5sbNode;

                c->st_vds[l]  = h->BSIM4v5vds;
                c->st_vgs[l]  = h->BSIM4v5vgs;
                c->st_vbs[l]  = h->BSIM4v5vbs;
                c->st_vbd[l]  = h->BSIM4v5vbd;
                c->st_vdbs[l] = h->BSIM4v5vdbs;
                c->st_vdbd[l] = h->BSIM4v5vdbd;
                c->st_vsbs[l] = h->BSIM4v5vsbs;
                c->st_vses[l] = h->BSIM4v5vses;
                c->st_vdes[l] = h->BSIM4v5vdes;
                c->st_qb[l]   = h->BSIM4v5qb;
                c->st_qg[l]   = h->BSIM4v5qg;
                c->st_qd[l]   = h->BSIM4v5qd;
                c->st_qs[l]   = h->BSIM4v5qs;
                c->st_qbs[l]  = h->BSIM4v5qbs;
                c->st_qbd[l]  = h->BSIM4v5qbd;
                c->st_cqb[l]  = h->BSIM4v5cqb;
                c->st_cqg[l]  = h->BSIM4v5cqg;
                c->st_cqd[l]  = h->BSIM4v5cqd;
                c->st_cqbs[l] = h->BSIM4v5cqbs;
                c->st_cqbd[l] = h->BSIM4v5cqbd;
                c->off_flag[l] = h->BSIM4v5off ? 1 : 0;

                c->type[l]  = (double) m->BSIM4v5type;
                c->m[l]     = h->BSIM4v5m;
                c->nf[l]    = h->BSIM4v5nf;
                c->vcrit[l] = m->BSIM4v5vcrit;
                c->vtm[l]   = m->BSIM4v5vtm;
                c->vtm0[l]  = m->BSIM4v5vtm0;
                c->tnom[l]  = m->BSIM4v5tnom;

                c->Nvtms[l] = m->BSIM4v5vtm * m->BSIM4v5SjctEmissionCoeff;
                c->Nvtmd[l] = m->BSIM4v5vtm * m->BSIM4v5DjctEmissionCoeff;
                if (h->BSIM4v5Aseff <= 0.0 && h->BSIM4v5Pseff <= 0.0)
                    c->SourceSatCurrent[l] = 1.0e-14;
                else
                    c->SourceSatCurrent[l] = h->BSIM4v5Aseff * m->BSIM4v5SjctTempSatCurDensity
                                           + h->BSIM4v5Pseff * m->BSIM4v5SjctSidewallTempSatCurDensity
                                           + p->BSIM4v5weffCJ * h->BSIM4v5nf * m->BSIM4v5SjctGateSidewallTempSatCurDensity;
                if (h->BSIM4v5Adeff <= 0.0 && h->BSIM4v5Pdeff <= 0.0)
                    c->DrainSatCurrent[l] = 1.0e-14;
                else
                    c->DrainSatCurrent[l] = h->BSIM4v5Adeff * m->BSIM4v5DjctTempSatCurDensity
                                          + h->BSIM4v5Pdeff * m->BSIM4v5DjctSidewallTempSatCurDensity
                                          + p->BSIM4v5weffCJ * h->BSIM4v5nf * m->BSIM4v5DjctGateSidewallTempSatCurDensity;
                c->vjsmFwd[l]  = h->BSIM4v5vjsmFwd;
                c->IVjsmFwd[l] = h->BSIM4v5IVjsmFwd;
                c->vjdmFwd[l]  = h->BSIM4v5vjdmFwd;
                c->IVjdmFwd[l] = h->BSIM4v5IVjdmFwd;

                c->Nvtmrs[l]    = m->BSIM4v5vtm0 * m->BSIM4v5njtstemp;
                c->Nvtmrssw[l]  = m->BSIM4v5vtm0 * m->BSIM4v5njtsswtemp;
                c->Nvtmrsswg[l] = m->BSIM4v5vtm0 * m->BSIM4v5njtsswgtemp;
                c->vtss[l]      = m->BSIM4v5vtss;
                c->vtsd[l]      = m->BSIM4v5vtsd;
                c->vtssws[l]    = m->BSIM4v5vtssws;
                c->vtsswd[l]    = m->BSIM4v5vtsswd;
                c->vtsswgs[l]   = m->BSIM4v5vtsswgs;
                c->vtsswgd[l]   = m->BSIM4v5vtsswgd;
                c->SjctRev[l]   = h->BSIM4v5SjctTempRevSatCur;
                c->SswRev[l]    = h->BSIM4v5SswTempRevSatCur;
                c->SswgRev[l]   = h->BSIM4v5SswgTempRevSatCur;
                c->DjctRev[l]   = h->BSIM4v5DjctTempRevSatCur;
                c->DswRev[l]    = h->BSIM4v5DswTempRevSatCur;
                c->DswgRev[l]   = h->BSIM4v5DswgTempRevSatCur;
                if (c->SjctRev[l] != 0.0 || c->SswRev[l] != 0.0 || c->SswgRev[l] != 0.0 ||
                    c->DjctRev[l] != 0.0 || c->DswRev[l] != 0.0 || c->DswgRev[l] != 0.0)
                    c->has_rev_tun = 1;

                c->vbsc[l]    = h->BSIM4v5vbsc;
                c->phi[l]     = p->BSIM4v5phi;
                c->sqrtPhi[l] = p->BSIM4v5sqrtPhi;
                c->Xdep0[l]   = p->BSIM4v5Xdep0;
                c->leff[l]    = p->BSIM4v5leff;
                c->weff[l]    = p->BSIM4v5weff;
                c->vbi[l]     = p->BSIM4v5vbi;
                c->factor1[l] = m->BSIM4v5factor1;
                c->dvt2[l]    = p->BSIM4v5dvt2;
                c->dvt2w[l]   = p->BSIM4v5dvt2w;
                c->dvt1[l]    = p->BSIM4v5dvt1;
                c->dvt0[l]    = p->BSIM4v5dvt0;
                c->dvt1w[l]   = p->BSIM4v5dvt1w;
                c->dvt0w[l]   = p->BSIM4v5dvt0w;
                c->lpe0_term[l] = p->BSIM4v5k1ox * (std::sqrt(1.0 + p->BSIM4v5lpe0 / p->BSIM4v5leff) - 1.0) * p->BSIM4v5sqrtPhi;
                c->kt1_eff[l]   = p->BSIM4v5kt1 + p->BSIM4v5kt1l / p->BSIM4v5leff;
                c->kt2[l]       = p->BSIM4v5kt2;
                c->Vth_NarrowW[l] = m->BSIM4v5toxe * p->BSIM4v5phi / (p->BSIM4v5weff + p->BSIM4v5w0);
                c->eta0[l]      = h->BSIM4v5eta0;
                c->etab[l]      = p->BSIM4v5etab;
                c->theta0vb0[l] = p->BSIM4v5theta0vb0;
                c->Lpe_Vb[l]    = std::sqrt(1.0 + p->BSIM4v5lpeb / p->BSIM4v5leff);
                c->type_vth0[l] = (double) m->BSIM4v5type * h->BSIM4v5vth0;
                c->k1ox[l]      = p->BSIM4v5k1ox;
                c->k1[l]        = p->BSIM4v5k1;
                c->k2ox[l]      = h->BSIM4v5k2ox;
                c->k3[l]        = p->BSIM4v5k3;
                c->k3b[l]       = p->BSIM4v5k3b;
                c->toxe[l]      = m->BSIM4v5toxe;
                c->coxe[l]      = m->BSIM4v5coxe;
                c->toxp[l]      = m->BSIM4v5toxp;
                c->coxp[l]      = m->BSIM4v5coxp;
                c->cit[l]       = p->BSIM4v5cit;
                c->nfactor[l]   = p->BSIM4v5nfactor;
                c->cdsc[l]      = p->BSIM4v5cdsc;
                c->cdscb[l]     = p->BSIM4v5cdscb;
                c->cdscd[l]     = p->BSIM4v5cdscd;
                c->dvtp0[l]     = p->BSIM4v5dvtp0;
                c->dvtp1[l]     = p->BSIM4v5dvtp1;
                if (p->BSIM4v5dvtp0 > 0.0) c->has_dvtp0 = 1;
                c->vfb_phi[l]   = h->BSIM4v5vfb + p->BSIM4v5phi;
                c->ngate[l]     = p->BSIM4v5ngate;
                if (p->BSIM4v5ngate > 1.0e18 && p->BSIM4v5ngate < 1.0e25) c->has_poly = 1;
                c->mstar[l]     = p->BSIM4v5mstar;
                c->voffcbn[l]   = p->BSIM4v5voffcbn;
                c->cdep0[l]     = p->BSIM4v5cdep0;

                c->dwg[l]       = p->BSIM4v5dwg;
                c->dwb[l]       = p->BSIM4v5dwb;
                c->prwg[l]      = p->BSIM4v5prwg;
                c->prwb[l]      = p->BSIM4v5prwb;
                c->rds0[l]      = p->BSIM4v5rds0;
                c->rdswmin[l]   = p->BSIM4v5rdswmin;
                c->xj[l]        = p->BSIM4v5xj;
                c->a0[l]        = p->BSIM4v5a0;
                c->b0_ov_wb1[l] = p->BSIM4v5b0 / (p->BSIM4v5weff + p->BSIM4v5b1);
                c->ags[l]       = p->BSIM4v5ags;
                c->keta[l]      = p->BSIM4v5keta;
                c->ua[l]        = p->BSIM4v5ua;
                c->ub[l]        = p->BSIM4v5ub;
                c->uc[l]        = p->BSIM4v5uc;
                c->ud[l]        = p->BSIM4v5ud;
                c->u0temp[l]    = h->BSIM4v5u0temp;
                c->vsattemp[l]  = h->BSIM4v5vsattemp;
                c->a1[l]        = p->BSIM4v5a1;
                c->a2[l]        = p->BSIM4v5a2;
                if (p->BSIM4v5a1 != 0.0) c->has_a1 = 1;
                c->delta[l]     = p->BSIM4v5delta;
                c->vtfbphi2[l]  = h->BSIM4v5vtfbphi2;
                c->fprout_sqrtL[l] = (p->BSIM4v5fprout > 0.0) ? (p->BSIM4v5fprout * std::sqrt(p->BSIM4v5leff)) : 0.0;
                if (p->BSIM4v5fprout > 0.0) c->has_fprout = 1;
                c->pvag[l]      = p->BSIM4v5pvag;
                c->pclm[l]      = p->BSIM4v5pclm;
                c->litl[l]      = p->BSIM4v5litl;
                c->thetaRout[l] = p->BSIM4v5thetaRout;
                c->pdiblb[l]    = p->BSIM4v5pdiblb;
                c->pditsd[l]    = p->BSIM4v5pditsd;
                c->pdits[l]     = p->BSIM4v5pdits;
                c->pditsl[l]    = m->BSIM4v5pditsl;
                if (p->BSIM4v5pdits > MIN_EXP) c->has_pdits = 1;
                c->pscbe1[l]    = p->BSIM4v5pscbe1;
                c->pscbe2[l]    = p->BSIM4v5pscbe2;
                if (p->BSIM4v5pscbe2 > 0.0) c->has_pscbe2 = 1;
                double a_tmp = p->BSIM4v5alpha0 + p->BSIM4v5alpha1 * p->BSIM4v5leff;
                c->alpha_eff[l] = (a_tmp > 0.0 && p->BSIM4v5beta0 > 0.0) ? (a_tmp / p->BSIM4v5leff) : 0.0;
                c->beta0[l]     = p->BSIM4v5beta0;
                if (c->alpha_eff[l] > 0.0) c->has_isub = 1;

                c->vfbsd[l]      = p->BSIM4v5vfbsd;
                c->vfbsdoff[l]   = p->BSIM4v5vfbsdoff;
                c->rs0[l]        = p->BSIM4v5rs0;
                c->rswmin[l]     = p->BSIM4v5rswmin;
                c->rd0[l]        = p->BSIM4v5rd0;
                c->rdwmin[l]     = p->BSIM4v5rdwmin;
                c->sourceCond[l] = h->BSIM4v5sourceConductance;
                c->drainCond[l]  = h->BSIM4v5drainConductance;

                c->agidl[l]        = p->BSIM4v5agidl;
                c->agidl_weffCJ[l] = p->BSIM4v5agidl * p->BSIM4v5weffCJ;
                c->bgidl[l]        = p->BSIM4v5bgidl;
                c->cgidl[l]        = p->BSIM4v5cgidl;
                c->egidl[l]        = p->BSIM4v5egidl;
                if (p->BSIM4v5agidl > 0.0 && p->BSIM4v5bgidl > 0.0 && p->BSIM4v5cgidl > 0.0)
                    c->has_gidl = 1;

                c->vfbzb[l]      = h->BSIM4v5vfbzb;
                c->nigc[l]       = p->BSIM4v5nigc;
                c->Aechvb[l]     = p->BSIM4v5Aechvb;
                c->Bechvb[l]     = p->BSIM4v5Bechvb;
                c->aigc[l]       = p->BSIM4v5aigc;
                c->bigc[l]       = p->BSIM4v5bigc;
                c->cigc[l]       = p->BSIM4v5cigc;
                c->pigcd[l]      = p->BSIM4v5pigcd;
                c->AechvbEdge[l] = p->BSIM4v5AechvbEdge;
                c->BechvbEdge[l] = p->BSIM4v5BechvbEdge;
                c->aigsd[l]      = p->BSIM4v5aigsd;
                c->bigsd[l]      = p->BSIM4v5bigsd;
                c->cigsd[l]      = p->BSIM4v5cigsd;
                c->nigbacc[l]    = p->BSIM4v5nigbacc;
                c->nigbinv[l]    = p->BSIM4v5nigbinv;
                c->eigbinv[l]    = p->BSIM4v5eigbinv;
                c->ToxRatio[l]   = p->BSIM4v5ToxRatio;
                c->aigbacc[l]    = p->BSIM4v5aigbacc;
                c->bigbacc[l]    = p->BSIM4v5bigbacc;
                c->cigbacc[l]    = p->BSIM4v5cigbacc;
                c->aigbinv[l]    = p->BSIM4v5aigbinv;
                c->bigbinv[l]    = p->BSIM4v5bigbinv;
                c->cigbinv[l]    = p->BSIM4v5cigbinv;

                c->CoxWL[l]         = m->BSIM4v5coxe * p->BSIM4v5weffCV * p->BSIM4v5leffCV * h->BSIM4v5nf;
                c->noff[l]          = p->BSIM4v5noff;
                c->voffcv[l]        = p->BSIM4v5voffcv;
                c->acde[l]          = p->BSIM4v5acde;
                c->ldeb[l]          = p->BSIM4v5ldeb;
                c->moin[l]          = p->BSIM4v5moin;
                c->abulkCVfactor[l] = p->BSIM4v5abulkCVfactor;

                c->czbd[l]    = m->BSIM4v5DunitAreaTempJctCap * h->BSIM4v5Adeff;
                c->czbs[l]    = m->BSIM4v5SunitAreaTempJctCap * h->BSIM4v5Aseff;
                c->czbdsw[l]  = m->BSIM4v5DunitLengthSidewallTempJctCap * h->BSIM4v5Pdeff;
                c->czbdswg[l] = m->BSIM4v5DunitLengthGateSidewallTempJctCap * p->BSIM4v5weffCJ * h->BSIM4v5nf;
                c->czbssw[l]  = m->BSIM4v5SunitLengthSidewallTempJctCap * h->BSIM4v5Pseff;
                c->czbsswg[l] = m->BSIM4v5SunitLengthGateSidewallTempJctCap * p->BSIM4v5weffCJ * h->BSIM4v5nf;
                c->MJS[l]     = m->BSIM4v5SbulkJctBotGradingCoeff;
                c->MJSWS[l]   = m->BSIM4v5SbulkJctSideGradingCoeff;
                c->MJSWGS[l]  = m->BSIM4v5SbulkJctGateSideGradingCoeff;
                c->MJD[l]     = m->BSIM4v5DbulkJctBotGradingCoeff;
                c->MJSWD[l]   = m->BSIM4v5DbulkJctSideGradingCoeff;
                c->MJSWGD[l]  = m->BSIM4v5DbulkJctGateSideGradingCoeff;
                c->PhiBS[l]    = m->BSIM4v5PhiBS;
                c->PhiBSWS[l]  = m->BSIM4v5PhiBSWS;
                c->PhiBSWGS[l] = m->BSIM4v5PhiBSWGS;
                c->PhiBD[l]    = m->BSIM4v5PhiBD;
                c->PhiBSWD[l]  = m->BSIM4v5PhiBSWD;
                c->PhiBSWGD[l] = m->BSIM4v5PhiBSWGD;

                c->cgdo_p[l]      = p->BSIM4v5cgdo;
                c->cgso_p[l]      = p->BSIM4v5cgso;
                c->cgbo_p[l]      = p->BSIM4v5cgbo;
                c->weffCV_cgdl[l] = p->BSIM4v5weffCV * p->BSIM4v5cgdl;
                c->ckappad[l]     = p->BSIM4v5ckappad;
                c->weffCV_cgsl[l] = p->BSIM4v5weffCV * p->BSIM4v5cgsl;
                c->ckappas[l]     = p->BSIM4v5ckappas;

                c->grbpd[l] = h->BSIM4v5grbpd;
                c->grbps[l] = h->BSIM4v5grbps;
                c->grbpb[l] = h->BSIM4v5grbpb;
                c->grbdb[l] = h->BSIM4v5grbdb;
                c->grbsb[l] = h->BSIM4v5grbsb;
            }
            g_plan.chunks.push_back(c);
        }
        for (size_t i = n8; i < n; ++i) {
            g_plan.fallback.push_back(vec[i]);
        }
    }

    const char *verb = std::getenv("NGSPICE_CUDSS_VERBOSE");
    if (verb && verb[0] != '\0' && verb[0] != '0') {
        fprintf(stderr,
            "[ngspice-cuDSS L1-B2 AVX-512 BSIM4v5] plan built: %zu SIMD8 chunks (%zu MOS) + %zu fallback MOS\n",
            g_plan.chunks.size(), g_plan.chunks.size() * 8, g_plan.fallback.size());
    }
}

template <int T_RBODY, int T_RDS, int T_IGC, int T_IGB>
[[gnu::noinline]]
static int eval_chunk_simd8_tpl(B4v5Simd8Chunk * __restrict__ c, CKTcircuit *ckt) {
    const double * __restrict__ rhsOld = ckt->CKTrhsOld;
    double * __restrict__ s0 = ckt->CKTstate0;
    const double * __restrict__ s1 = ckt->CKTstate1;
    const double * __restrict__ s2 = ckt->CKTstate2;
    int gear_pred_rhs = 0;
#if defined(KLU) && defined(NGSPICE_CUDSS)
    if (ckt->CKTkluMODE && ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
        ckt->CKTmatrix->SMPkluMatrix->CUDSS_gear_pred_active)
        gear_pred_rhs = 1;
#endif
#ifndef PREDICTOR
    const int is_pred_secant = ((ckt->CKTmode & MODEINITPRED) && !gear_pred_rhs) ? 1 : 0;
    const int is_pred_rhs    = ((ckt->CKTmode & MODEINITPRED) &&  gear_pred_rhs) ? 1 : 0;
#else
    const int is_pred_secant = 0;
    const int is_pred_rhs    = (ckt->CKTmode & MODEINITPRED) ? 1 : 0;
#endif
    const double xfact = is_pred_secant ? (ckt->CKTdelta / ckt->CKTdeltaOld[1]) : 0.0;
    const double gmin = ckt->CKTgmin;
    const double ag0_s = ckt->CKTag[0];
    const int rbodyMod = (T_RBODY >= 0) ? T_RBODY : c->rbodyMod;
    const int rdsMod   = (T_RDS   >= 0) ? T_RDS   : c->rdsMod;
    const int igcMod   = (T_IGC   >= 0) ? T_IGC   : c->igcMod;
    const int igbMod   = (T_IGB   >= 0) ? T_IGB   : c->igbMod;

    /* v0.9: Exact-convTest-safe & charge-conserving 8-MOS chunk device bypass on transient
     * MODEINITFLOAT (iterno 2..4). Per-lane c->last_dv_max[l] enforces ALL 7 BSIM4v5convTest
     * branches (Id, Isub/Ib, GIDL/GISL, rdsMod Ises/Ided, igcMod Igs/Igd, igbMod Igb) PLUS
     * m-scaled capacitive charge conservation (m * |ag0| * C_tot * dv). */
    int chord_iterno_ok = 1;
#if defined(KLU) && defined(NGSPICE_CUDSS)
    if (ckt->CKTkluMODE && ckt->CKTmatrix && ckt->CKTmatrix->SMPkluMatrix &&
        ckt->CKTmatrix->SMPkluMatrix->CUDSS_chord_iterno >= 5)
        chord_iterno_ok = 0;
#endif
    if (g_b4v5_bypass_en && !g_simd8_verify && !is_pred_secant && !is_pred_rhs &&
        chord_iterno_ok &&
        (ckt->CKTmode & MODETRAN) && (ckt->CKTmode & MODEINITFLOAT) &&
        !(ckt->CKTmode & (MODEINITTRAN | MODEINITJCT | MODEINITFIX | MODEINITSMSIG | MODEINITPRED)) &&
        ckt->CKTtime > 0.0 && ckt->CKTdelta > 0.0 && ckt->CKTsrcFact == 1.0 &&
        c->last_valid &&
        c->last_s0 == s0 && c->last_s1 == s1 &&
        c->last_time == ckt->CKTtime && c->last_delta == ckt->CKTdelta &&
        c->last_ag0 == ag0_s && c->last_ag1 == ckt->CKTag[1] && c->last_ag2 == ckt->CKTag[2] &&
        c->last_gmin == gmin && c->last_order == ckt->CKTorder &&
        c->last_method == ckt->CKTintegrateMethod) {
        int can_skip = 1;
        for (int l = 0; l < 8; ++l) {
            double tp = c->type[l];
            double vsp = rhsOld[c->sNodePrime[l]];
            double dv = std::fabs(tp * (rhsOld[c->dNodePrime[l]] - vsp) - s0[c->st_vds[l]]);
            double d1 = std::fabs(tp * (rhsOld[c->gNodePrime[l]] - vsp) - s0[c->st_vgs[l]]);
            double d2 = std::fabs(tp * (rhsOld[c->bNodePrime[l]] - vsp) - s0[c->st_vbs[l]]);
            if (d1 > dv) dv = d1;
            if (d2 > dv) dv = d2;
            if (rbodyMod) {
                double d3 = std::fabs(tp * (rhsOld[c->dbNode[l]] - vsp) - s0[c->st_vdbs[l]]);
                double d4 = std::fabs(tp * (rhsOld[c->sbNode[l]] - vsp) - s0[c->st_vsbs[l]]);
                if (d3 > dv) dv = d3;
                if (d4 > dv) dv = d4;
            }
            if (rdsMod) {
                double d5 = std::fabs(tp * (rhsOld[c->sNode[l]] - vsp) - s0[c->st_vses[l]]);
                double d6 = std::fabs(tp * (rhsOld[c->dNode[l]] - vsp) - s0[c->st_vdes[l]]);
                if (d5 > dv) dv = d5;
                if (d6 > dv) dv = d6;
            }
            if (dv > c->last_dv_max[l]) {
                can_skip = 0;
                break;
            }
        }
        if (can_skip) return OK;
    }

    alignas(64) double vds_a[8], vgs_a[8], vbs_a[8], vbd_a[8];
    alignas(64) double vdbs_a[8], vdbd_a[8], vsbs_a[8], vses_a[8], vdes_a[8];
    int check_a[8];

    /* 1. Per-lane voltage gather & SPICE limiting (exact match to b4v5ld.c lines 470-1179) */
    for (int l = 0; l < 8; ++l) {
        BSIM4v5instance *h = c->inst[l];
        double vds, vgs, vbs, vdbs, vsbs, vses, vdes;
        double vds0, vgs0, vbs0, vbd0, vdbs0, vdbd0, vsbs0, vses0, vdes0;
        if (is_pred_secant) {
            vds0 = s1[c->st_vds[l]]; s0[c->st_vds[l]] = vds0;
            vds  = (1.0 + xfact) * vds0 - xfact * s2[c->st_vds[l]];
            vgs0 = s1[c->st_vgs[l]]; s0[c->st_vgs[l]] = vgs0;
            vgs  = (1.0 + xfact) * vgs0 - xfact * s2[c->st_vgs[l]];
            vbs0 = s1[c->st_vbs[l]]; s0[c->st_vbs[l]] = vbs0;
            vbs  = (1.0 + xfact) * vbs0 - xfact * s2[c->st_vbs[l]];
            vbd0 = vbs0 - vds0; s0[c->st_vbd[l]] = vbd0;
            if (rbodyMod) {
                vdbs0 = s1[c->st_vdbs[l]]; s0[c->st_vdbs[l]] = vdbs0;
                vdbs  = (1.0 + xfact) * vdbs0 - xfact * s2[c->st_vdbs[l]];
                vdbd0 = vdbs0 - vds0; s0[c->st_vdbd[l]] = vdbd0;
                vsbs0 = s1[c->st_vsbs[l]]; s0[c->st_vsbs[l]] = vsbs0;
                vsbs  = (1.0 + xfact) * vsbs0 - xfact * s2[c->st_vsbs[l]];
            } else {
                vdbs = vdbs0 = vdbd0 = vsbs = vsbs0 = 0.0;
            }
            if (rdsMod) {
                vses0 = s1[c->st_vses[l]]; s0[c->st_vses[l]] = vses0;
                vses  = (1.0 + xfact) * vses0 - xfact * s2[c->st_vses[l]];
                vdes0 = s1[c->st_vdes[l]]; s0[c->st_vdes[l]] = vdes0;
                vdes  = (1.0 + xfact) * vdes0 - xfact * s2[c->st_vdes[l]];
            } else {
                vses = vses0 = vdes = vdes0 = 0.0;
            }
        } else {
            double tp = c->type[l];
            double vsp = rhsOld[c->sNodePrime[l]];
            vds = tp * (rhsOld[c->dNodePrime[l]] - vsp);
            vgs = tp * (rhsOld[c->gNodePrime[l]] - vsp);
            vbs = tp * (rhsOld[c->bNodePrime[l]] - vsp);
            if (is_pred_rhs) {
                vds0 = s1[c->st_vds[l]]; s0[c->st_vds[l]] = vds0;
                vgs0 = s1[c->st_vgs[l]]; s0[c->st_vgs[l]] = vgs0;
                vbs0 = s1[c->st_vbs[l]]; s0[c->st_vbs[l]] = vbs0;
                vbd0 = vbs0 - vds0;      s0[c->st_vbd[l]] = vbd0;
            } else {
                vds0 = s0[c->st_vds[l]];
                vgs0 = s0[c->st_vgs[l]];
                vbs0 = s0[c->st_vbs[l]];
                vbd0 = s0[c->st_vbd[l]];
            }
            if (rbodyMod) {
                vdbs  = tp * (rhsOld[c->dbNode[l]] - vsp);
                vsbs  = tp * (rhsOld[c->sbNode[l]] - vsp);
                if (is_pred_rhs) {
                    vdbs0 = s1[c->st_vdbs[l]]; s0[c->st_vdbs[l]] = vdbs0;
                    vdbd0 = vdbs0 - vds0;      s0[c->st_vdbd[l]] = vdbd0;
                    vsbs0 = s1[c->st_vsbs[l]]; s0[c->st_vsbs[l]] = vsbs0;
                } else {
                    vdbs0 = s0[c->st_vdbs[l]];
                    vdbd0 = s0[c->st_vdbd[l]];
                    vsbs0 = s0[c->st_vsbs[l]];
                }
            } else {
                vdbs = vdbs0 = vdbd0 = vsbs = vsbs0 = 0.0;
            }
            if (rdsMod) {
                vses  = tp * (rhsOld[c->sNode[l]] - vsp);
                vdes  = tp * (rhsOld[c->dNode[l]] - vsp);
                if (is_pred_rhs) {
                    vses0 = s1[c->st_vses[l]]; s0[c->st_vses[l]] = vses0;
                    vdes0 = s1[c->st_vdes[l]]; s0[c->st_vdes[l]] = vdes0;
                } else {
                    vses0 = s0[c->st_vses[l]];
                    vdes0 = s0[c->st_vdes[l]];
                }
            } else {
                vses = vses0 = vdes = vdes0 = 0.0;
            }
        }
        double vgdo = vgs0 - vds0;
        double vbd  = vbs - vds;
        double vdbd = vdbs - vds;
        double vgd  = vgs - vds;
        double von  = h->BSIM4v5von;

        if (vds0 >= 0.0) {
            vgs = fast_fetlim(vgs, vgs0, von);
            vds = vgs - vgd;
            vds = fast_limvds(vds, vds0);
            vgd = vgs - vds;
            if (rdsMod) {
                vdes = fast_limvds(vdes, vdes0);
                vses = -fast_limvds(-vses, -vses0);
            }
        } else {
            vgd = fast_fetlim(vgd, vgdo, von);
            vds = vgs - vgd;
            vds = -fast_limvds(-vds, -vds0);
            vgs = vgd + vds;
            if (rdsMod) {
                vdes = -fast_limvds(-vdes, -vdes0);
                vses = fast_limvds(vses, vses0);
            }
        }

        int chk = 1, chk1 = 1, chk2 = 1;
        if (vds >= 0.0) {
            vbs = fast_pnjlim(vbs, vbs0, CONSTvt0, c->vcrit[l], &chk);
            vbd = vbs - vds;
            if (rbodyMod) {
                vdbs = fast_pnjlim(vdbs, vdbs0, CONSTvt0, c->vcrit[l], &chk1);
                vdbd = vdbs - vds;
                vsbs = fast_pnjlim(vsbs, vsbs0, CONSTvt0, c->vcrit[l], &chk2);
                chk = (chk1 == 0 && chk2 == 0) ? 0 : 1;
            }
        } else {
            vbd = fast_pnjlim(vbd, vbd0, CONSTvt0, c->vcrit[l], &chk);
            vbs = vbd + vds;
            if (rbodyMod) {
                vdbd = fast_pnjlim(vdbd, vdbd0, CONSTvt0, c->vcrit[l], &chk1);
                vdbs = vdbd + vds;
                double vsbdo = vsbs0 - vds0;
                double vsbd  = vsbs - vds;
                vsbd = fast_pnjlim(vsbd, vsbdo, CONSTvt0, c->vcrit[l], &chk2);
                vsbs = vsbd + vds;
                chk = (chk1 == 0 && chk2 == 0) ? 0 : 1;
            }
        }
        vds_a[l] = vds; vgs_a[l] = vgs; vbs_a[l] = vbs; vbd_a[l] = vbs - vds;
        vdbs_a[l] = vdbs; vdbd_a[l] = vdbs - vds; vsbs_a[l] = vsbs;
        vses_a[l] = vses; vdes_a[l] = vdes;
        check_a[l] = chk;
    }

    /* 2. Load 8-wide AVX-512 vectors */
    v8d vds  = v8d::load(vds_a);
    v8d vgs  = v8d::load(vgs_a);
    v8d vbs  = v8d::load(vbs_a);
    v8d vbd  = vbs - vds;
    v8d vgd  = vgs - vds;
    v8d vgb  = vgs - vbs;
    v8d vdbs = v8d::load(vdbs_a);
    v8d vdbd = vdbs - vds;
    v8d vsbs = v8d::load(vsbs_a);
    v8d vses = v8d::load(vses_a);
    v8d vdes = v8d::load(vdes_a);

    v8d vbs_jct = rbodyMod ? vsbs : vbs;
    v8d vbd_jct = rbodyMod ? vdbd : vbd;
    v8d vgmin(gmin);

    /* 3. Junction diode DC (dioMod == 1) */
    v8d Nvtms = v8d::load(c->Nvtms);
    v8d Nvtmd = v8d::load(c->Nvtmd);
    v8d SrcSat = v8d::load(c->SourceSatCurrent);
    v8d DrnSat = v8d::load(c->DrainSatCurrent);
    v8d vjsmFwd = v8d::load(c->vjsmFwd);
    v8d IVjsmFwd = v8d::load(c->IVjsmFwd);
    v8d vjdmFwd = v8d::load(c->vjdmFwd);
    v8d IVjdmFwd = v8d::load(c->IVjdmFwd);

    v8d gbs, cbs, gbd, cbd;
    {
        v8d T2 = vbs_jct / Nvtms;
        __mmask8 m_le0 = (SrcSat <= v8d(0.0));
        __mmask8 m_lo  = (T2 < v8d(-EXP_THRESHOLD));
        __mmask8 m_mid = (vbs_jct <= vjsmFwd);
        v8d evbs = v8_exp_m(m_mid & ~m_lo & ~m_le0, T2, v8d(1.0));
        v8d T0_hi = IVjsmFwd / Nvtms;
        v8d g_hi = T0_hi + vgmin;
        v8d c_hi = IVjsmFwd - SrcSat + T0_hi * (vbs_jct - vjsmFwd) + vgmin * vbs_jct;
        v8d g_mid = SrcSat * evbs / Nvtms + vgmin;
        v8d c_mid = SrcSat * (evbs - v8d(1.0)) + vgmin * vbs_jct;
        v8d g_lo  = vgmin;
        v8d c_lo  = SrcSat * v8d(MIN_EXP - 1.0) + vgmin * vbs_jct;
        gbs = v8_sel(m_le0, vgmin, v8_sel(m_lo, g_lo, v8_sel(m_mid, g_mid, g_hi)));
        cbs = v8_sel(m_le0, vgmin * vbs_jct, v8_sel(m_lo, c_lo, v8_sel(m_mid, c_mid, c_hi)));
    }
    {
        v8d T2 = vbd_jct / Nvtmd;
        __mmask8 m_le0 = (DrnSat <= v8d(0.0));
        __mmask8 m_lo  = (T2 < v8d(-EXP_THRESHOLD));
        __mmask8 m_mid = (vbd_jct <= vjdmFwd);
        v8d evbd = v8_exp_m(m_mid & ~m_lo & ~m_le0, T2, v8d(1.0));
        v8d T0_hi = IVjdmFwd / Nvtmd;
        v8d g_hi = T0_hi + vgmin;
        v8d c_hi = IVjdmFwd - DrnSat + T0_hi * (vbd_jct - vjdmFwd) + vgmin * vbd_jct;
        v8d g_mid = DrnSat * evbd / Nvtmd + vgmin;
        v8d c_mid = DrnSat * (evbd - v8d(1.0)) + vgmin * vbd_jct;
        v8d g_lo  = vgmin;
        v8d c_lo  = DrnSat * v8d(MIN_EXP - 1.0) + vgmin * vbd_jct;
        gbd = v8_sel(m_le0, vgmin, v8_sel(m_lo, g_lo, v8_sel(m_mid, g_mid, g_hi)));
        cbd = v8_sel(m_le0, vgmin * vbd_jct, v8_sel(m_lo, c_lo, v8_sel(m_mid, c_mid, c_hi)));
    }

    if (c->has_rev_tun) {
        auto add_rev = [&](v8d vj, v8d vt, v8d Nv, v8d sat, v8d &gj, v8d &cj) {
            if (!(sat != v8d(0.0))) return;
            __mmask8 m_c = ((vt - vj) < (vt * v8d(1.0e-3)));
            v8d T9_a(1.0e3);
            v8d T0_a = -vj / Nv * T9_a;
            v8d T9_b = v8d(1.0) / v8_sel(m_c, v8d(1.0), vt - vj);
            v8d T0_b = -vj / Nv * vt * T9_b;
            v8d dT0_b = vt / Nv * (T9_b + vj * T9_b * T9_b);
            v8d T0 = v8_sel(m_c, T0_a, T0_b);
            v8d T1, T10;
            v8_dexp(T0, T1, T10);
            v8d dT1 = v8_sel(m_c, T10 / Nv * T9_a, T10 * dT0_b);
            gj += sat * dT1;
            cj -= sat * (T1 - v8d(1.0));
        };
        v8d Nvtmrs = v8d::load(c->Nvtmrs);
        v8d Nvtmrssw = v8d::load(c->Nvtmrssw);
        v8d Nvtmrsswg = v8d::load(c->Nvtmrsswg);
        add_rev(vbs_jct, v8d::load(c->vtss),    Nvtmrs,    v8d::load(c->SjctRev), gbs, cbs);
        add_rev(vbd_jct, v8d::load(c->vtsd),    Nvtmrs,    v8d::load(c->DjctRev), gbd, cbd);
        add_rev(vbs_jct, v8d::load(c->vtssws),  Nvtmrssw,  v8d::load(c->SswRev),  gbs, cbs);
        add_rev(vbd_jct, v8d::load(c->vtsswd),  Nvtmrssw,  v8d::load(c->DswRev),  gbd, cbd);
        add_rev(vbs_jct, v8d::load(c->vtsswgs), Nvtmrsswg, v8d::load(c->SswgRev), gbs, cbs);
        add_rev(vbd_jct, v8d::load(c->vtsswgd), Nvtmrsswg, v8d::load(c->DswgRev), gbd, cbd);
    }

    /* 4. Mode flip (handles mixed forward/reverse lanes simultaneously!) */
    __mmask8 m_fwd = (vds >= v8d(0.0));
    v8d Vds = v8_sel(m_fwd, vds, -vds);
    v8d Vgs = v8_sel(m_fwd, vgs, vgd);
    v8d Vbs = v8_sel(m_fwd, vbs, vbd);

    /* 5. Vbseff, Phis, Xdep */
    v8d vbsc = v8d::load(c->vbsc);
    v8d phi  = v8d::load(c->phi);
    v8d sqrtPhi = v8d::load(c->sqrtPhi);
    v8d Xdep0 = v8d::load(c->Xdep0);
    v8d Leff = v8d::load(c->leff);
    v8d Vtm  = v8d::load(c->vtm);
    v8d Vbseff, dVbseff_dVb;
    {
        v8d T0 = Vbs - vbsc - v8d(0.001);
        v8d T1 = v8_sqrt(T0 * T0 - v8d(0.004) * vbsc);
        __mmask8 m_ge = (T0 >= v8d(0.0));
        v8d T2 = v8d(-0.002) / v8_sel(m_ge, v8d(1.0), T1 - T0);
        Vbseff = v8_sel(m_ge, vbsc + v8d(0.5) * (T0 + T1), vbsc * (v8d(1.0) + T2));
        dVbseff_dVb = v8_sel(m_ge, v8d(0.5) * (v8d(1.0) + T0 / T1), T2 * vbsc / T1);

        v8d T9 = v8d(0.95) * phi;
        T0 = T9 - Vbseff - v8d(0.001);
        T1 = v8_sqrt(T0 * T0 + v8d(0.004) * T9);
        Vbseff = T9 - v8d(0.5) * (T0 + T1);
        dVbseff_dVb *= v8d(0.5) * (v8d(1.0) + T0 / T1);
    }

    v8d Phis = phi - Vbseff;
    v8d sqrtPhis = v8_sqrt(Phis);
    v8d dsqrtPhis_dVb = v8d(-0.5) / sqrtPhis;
    v8d Xdep = Xdep0 * sqrtPhis / sqrtPhi;
    v8d dXdep_dVb = (Xdep0 / sqrtPhi) * dsqrtPhis_dVb;

    /* 6. Vth Calculation */
    v8d factor1 = v8d::load(c->factor1);
    v8d dvt2 = v8d::load(c->dvt2);
    v8d dvt2w = v8d::load(c->dvt2w);
    v8d dvt1 = v8d::load(c->dvt1);
    v8d dvt0 = v8d::load(c->dvt0);
    v8d dvt1w = v8d::load(c->dvt1w);
    v8d dvt0w = v8d::load(c->dvt0w);
    v8d weff_p = v8d::load(c->weff);
    v8d V0 = v8d::load(c->vbi) - phi;

    v8d T3_xd = v8_sqrt(Xdep);
    v8d lt1, dlt1_dVb;
    {
        v8d T0 = dvt2 * Vbseff;
        __mmask8 m_ge = (T0 >= v8d(-0.5));
        v8d T4 = v8d(1.0) / v8_sel(m_ge, v8d(1.0), v8d(3.0) + v8d(8.0) * T0);
        v8d T1 = v8_sel(m_ge, v8d(1.0) + T0, (v8d(1.0) + v8d(3.0) * T0) * T4);
        v8d T2 = v8_sel(m_ge, dvt2, dvt2 * T4 * T4);
        lt1 = factor1 * T3_xd * T1;
        dlt1_dVb = factor1 * (v8d(0.5) / T3_xd * T1 * dXdep_dVb + T3_xd * T2);
    }
    v8d ltw, dltw_dVb;
    {
        v8d T0 = dvt2w * Vbseff;
        __mmask8 m_ge = (T0 >= v8d(-0.5));
        v8d T4 = v8d(1.0) / v8_sel(m_ge, v8d(1.0), v8d(3.0) + v8d(8.0) * T0);
        v8d T1 = v8_sel(m_ge, v8d(1.0) + T0, (v8d(1.0) + v8d(3.0) * T0) * T4);
        v8d T2 = v8_sel(m_ge, dvt2w, dvt2w * T4 * T4);
        ltw = factor1 * T3_xd * T1;
        dltw_dVb = factor1 * (v8d(0.5) / T3_xd * T1 * dXdep_dVb + T3_xd * T2);
    }

    v8d Theta0, dTheta0_dVb;
    {
        v8d T0 = dvt1 * Leff / lt1;
        __mmask8 m_lt = (T0 < v8d(EXP_THRESHOLD));
        v8d T1 = v8_exp_m(m_lt, T0, v8d(1.0));
        v8d T2 = T1 - v8d(1.0);
        v8d T4 = T2 * T2 + v8d(2.0 * MIN_EXP) * T1;
        v8d dT1 = -T0 * T1 * dlt1_dVb / lt1;
        Theta0 = v8_sel(m_lt, T1 / T4, v8d(1.0 / (MAX_EXP - 2.0)));
        dTheta0_dVb = v8_sel(m_lt, dT1 * (T4 - v8d(2.0) * T1 * (T2 + v8d(MIN_EXP))) / (T4 * T4), v8d(0.0));
    }
    v8d Delt_vth = dvt0 * Theta0 * V0;
    v8d dDelt_vth_dVb = dvt0 * dTheta0_dVb * V0;

    v8d T2_w, dT2_w_dVb;
    {
        v8d T0 = dvt1w * weff_p * Leff / ltw;
        __mmask8 m_lt = (T0 < v8d(EXP_THRESHOLD));
        v8d T1 = v8_exp_m(m_lt, T0, v8d(1.0));
        v8d T2 = T1 - v8d(1.0);
        v8d T4 = T2 * T2 + v8d(2.0 * MIN_EXP) * T1;
        v8d dT1 = -T0 * T1 * dltw_dVb / ltw;
        v8d T5 = v8_sel(m_lt, T1 / T4, v8d(1.0 / (MAX_EXP - 2.0)));
        v8d dT5 = v8_sel(m_lt, dT1 * (T4 - v8d(2.0) * T1 * (T2 + v8d(MIN_EXP))) / (T4 * T4), v8d(0.0));
        T2_w = dvt0w * T5 * V0;
        dT2_w_dVb = dvt0w * dT5 * V0;
    }

    v8d TempRatio = v8d(ckt->CKTtemp) / v8d::load(c->tnom) - v8d(1.0);
    v8d kt2 = v8d::load(c->kt2);
    v8d T1_temp = v8d::load(c->lpe0_term) + (v8d::load(c->kt1_eff) + kt2 * Vbseff) * TempRatio;
    v8d Vth_NarrowW = v8d::load(c->Vth_NarrowW);
    v8d etab = v8d::load(c->etab);
    v8d theta0vb0 = v8d::load(c->theta0vb0);
    v8d dDIBL_Sft_dVd, DIBL_Sft, T4_eta;
    {
        v8d T3 = v8d::load(c->eta0) + etab * Vbseff;
        __mmask8 m_lt = (T3 < v8d(1.0e-4));
        v8d T9 = v8d(1.0) / (v8d(3.0) - v8d(2.0e4) * T3);
        T3 = v8_sel(m_lt, (v8d(2.0e-4) - T3) * T9, T3);
        T4_eta = v8_sel(m_lt, T9 * T9, v8d(1.0));
        dDIBL_Sft_dVd = T3 * theta0vb0;
        DIBL_Sft = dDIBL_Sft_dVd * Vds;
    }

    v8d Lpe_Vb = v8d::load(c->Lpe_Vb);
    v8d k1ox = v8d::load(c->k1ox);
    v8d k2ox = v8d::load(c->k2ox);
    v8d k3b  = v8d::load(c->k3b);
    v8d Vth = v8d::load(c->type_vth0) + (k1ox * sqrtPhis - v8d::load(c->k1) * sqrtPhi) * Lpe_Vb
            - k2ox * Vbseff - Delt_vth - T2_w + (v8d::load(c->k3) + k3b * Vbseff) * Vth_NarrowW
            + T1_temp - DIBL_Sft;
    v8d dVth_dVb = Lpe_Vb * k1ox * dsqrtPhis_dVb - k2ox - dDelt_vth_dVb - dT2_w_dVb
                 + k3b * Vth_NarrowW - etab * Vds * theta0vb0 * T4_eta + kt2 * TempRatio;
    v8d dVth_dVd = -dDIBL_Sft_dVd;

    /* 7. Calculate n */
    v8d coxe = v8d::load(c->coxe);
    v8d toxe = v8d::load(c->toxe);
    v8d n, dn_dVb, dn_dVd, nstar_v;
    {
        v8d tmp1 = v8d(EPSSI) / Xdep;
        v8d cit_v = v8d::load(c->cit);
        nstar_v = (Vtm / v8d(Charge_q)) * (coxe + tmp1 + cit_v);
        v8d tmp2 = v8d::load(c->nfactor) * tmp1;
        v8d cdscb = v8d::load(c->cdscb);
        v8d cdscd = v8d::load(c->cdscd);
        v8d tmp3 = v8d::load(c->cdsc) + cdscb * Vbseff + cdscd * Vds;
        v8d tmp4 = (tmp2 + tmp3 * Theta0 + cit_v) / coxe;
        __mmask8 m_ge = (tmp4 >= v8d(-0.5));
        v8d T0 = v8d(1.0) / v8_sel(m_ge, v8d(1.0), v8d(3.0) + v8d(8.0) * tmp4);
        n = v8_sel(m_ge, v8d(1.0) + tmp4, (v8d(1.0) + v8d(3.0) * tmp4) * T0);
        v8d scale = v8_sel(m_ge, v8d(1.0), T0 * T0);
        dn_dVb = (-tmp2 / Xdep * dXdep_dVb + tmp3 * dTheta0_dVb + cdscb * Theta0) / coxe * scale;
        dn_dVd = cdscd * Theta0 / coxe * scale;
    }

    /* 8. Pocket implant Vth correction (dvtp0 > 0) */
    if (c->has_dvtp0) {
        v8d dvtp0 = v8d::load(c->dvtp0);
        v8d dvtp1 = v8d::load(c->dvtp1);
        __mmask8 m_p = (dvtp0 > v8d(0.0));
        v8d T0 = -dvtp1 * Vds;
        __mmask8 m_lo = (T0 < v8d(-EXP_THRESHOLD));
        v8d eT0 = v8_exp_m(m_p & ~m_lo, T0, v8d(1.0));
        v8d T2  = v8_sel(m_lo, v8d(MIN_EXP), eT0);
        v8d dT2_dVd = v8_sel(m_lo, v8d(0.0), -dvtp1 * T2);
        v8d T3 = Leff + dvtp0 * (v8d(1.0) + T2);
        v8d dT3_dVd = dvtp0 * dT2_dVd;
        v8d T4 = Vtm * v8_log_m(m_p, Leff / T3, v8d(0.0));
        v8d dT4_dVd = -Vtm * dT3_dVd / T3;
        Vth      = v8_sel(m_p, Vth - n * T4, Vth);
        dVth_dVd = v8_sel(m_p, dVth_dVd - (dn_dVd * T4 + n * dT4_dVd), dVth_dVd);
        dVth_dVb = v8_sel(m_p, dVth_dVb - T4 * dn_dVb, dVth_dVb);
    }

    /* 9. Poly gate depletion */
    v8d vgs_eff, dvgs_eff_dvg, vgd_eff, dvgd_eff_dvg;
    if (c->has_poly) {
        v8d vfb_phi = v8d::load(c->vfb_phi);
        v8d ngate = v8d::load(c->ngate);
        v8_polyDepletion(vfb_phi, ngate, coxe, vgs, vgs_eff, dvgs_eff_dvg);
        v8_polyDepletion(vfb_phi, ngate, coxe, vgd, vgd_eff, dvgd_eff_dvg);
    } else {
        vgs_eff = vgs; dvgs_eff_dvg = v8d(1.0);
        vgd_eff = vgd; dvgd_eff_dvg = v8d(1.0);
    }
    v8d Vgs_eff      = v8_sel(m_fwd, vgs_eff, vgd_eff);
    v8d dVgs_eff_dVg = v8_sel(m_fwd, dvgs_eff_dvg, dvgd_eff_dvg);
    v8d Vgst         = Vgs_eff - Vth;

    /* 10. Vgsteff */
    v8d mstar = v8d::load(c->mstar);
    v8d Vgsteff, dVgsteff_dVg, dVgsteff_dVd, dVgsteff_dVb;
    {
        v8d T0 = n * Vtm;
        v8d T1 = mstar * Vgst;
        v8d T2 = T1 / T0;
        __mmask8 m_hi = (T2 > v8d(EXP_THRESHOLD));
        __mmask8 m_lo = (T2 < v8d(-EXP_THRESHOLD));
        __mmask8 m_mid = ~(m_hi | m_lo);
        v8d ExpV = v8_exp_m(m_mid, T2, v8d(1.0));
        v8d T3_m = Vtm * v8_log_m(m_mid, v8d(1.0) + ExpV, v8d(0.0));
        v8d T10_m = n * T3_m;
        v8d dT10_g_m = mstar * ExpV / (v8d(1.0) + ExpV);
        v8d dT10_b_m = T3_m * dn_dVb - dT10_g_m * (dVth_dVb + Vgst * dn_dVb / n);
        v8d dT10_d_m = T3_m * dn_dVd - dT10_g_m * (dVth_dVd + Vgst * dn_dVd / n);
        dT10_g_m *= dVgs_eff_dVg;

        v8d T10_lo_base = Vtm * v8d(std::log(1.0 + MIN_EXP));
        v8d T10 = v8_sel(m_hi, T1, v8_sel(m_lo, T10_lo_base * n, T10_m));
        v8d dT10_g = v8_sel(m_hi, mstar * dVgs_eff_dVg, v8_sel(m_lo, v8d(0.0), dT10_g_m));
        v8d dT10_d = v8_sel(m_hi, -dVth_dVd * mstar, v8_sel(m_lo, T10_lo_base * dn_dVd, dT10_d_m));
        v8d dT10_b = v8_sel(m_hi, -dVth_dVb * mstar, v8_sel(m_lo, T10_lo_base * dn_dVb, dT10_b_m));

        v8d T1b = v8d::load(c->voffcbn) - (v8d(1.0) - mstar) * Vgst;
        v8d T2b = T1b / T0;
        __mmask8 mb_lo = (T2b < v8d(-EXP_THRESHOLD));
        __mmask8 mb_hi = (T2b > v8d(EXP_THRESHOLD));
        v8d coxe_ov_cdep0 = coxe / v8d::load(c->cdep0);
        v8d ExpVb = v8_exp_m(~(mb_hi | mb_lo), T2b, v8d(1.0));
        v8d T4b = coxe_ov_cdep0 * ExpVb;
        v8d T5b = T1b * T4b / T0;
        v8d T9_m = mstar + n * T4b;
        v8d dT9_g_m = coxe_ov_cdep0 * (mstar - v8d(1.0)) * ExpVb / Vtm;
        v8d dT9_b_m = T4b * dn_dVb - dT9_g_m * dVth_dVb - T5b * dn_dVb;
        v8d dT9_d_m = T4b * dn_dVd - dT9_g_m * dVth_dVd - T5b * dn_dVd;
        dT9_g_m *= dVgs_eff_dVg;

        v8d T3_clamp = coxe_ov_cdep0 * v8_sel(mb_lo, v8d(MIN_EXP), v8d(MAX_EXP));
        __mmask8 mb_cl = mb_lo | mb_hi;
        v8d T9    = v8_sel(mb_cl, mstar + T3_clamp * n, T9_m);
        v8d dT9_g = v8_sel(mb_cl, v8d(0.0), dT9_g_m);
        v8d dT9_d = v8_sel(mb_cl, dn_dVd * T3_clamp, dT9_d_m);
        v8d dT9_b = v8_sel(mb_cl, dn_dVb * T3_clamp, dT9_b_m);

        Vgsteff = T10 / T9;
        v8d invT9sq = v8d(1.0) / (T9 * T9);
        dVgsteff_dVg = (T9 * dT10_g - T10 * dT9_g) * invT9sq;
        dVgsteff_dVd = (T9 * dT10_d - T10 * dT9_d) * invT9sq;
        dVgsteff_dVb = (T9 * dT10_b - T10 * dT9_b) * invT9sq;
    }

    /* 11. Effective channel geometry & Rds */
    v8d T9_sphi = sqrtPhis - sqrtPhi;
    v8d dwg = v8d::load(c->dwg);
    v8d dwb = v8d::load(c->dwb);
    v8d Weff = weff_p - v8d(2.0) * (dwg * Vgsteff + dwb * T9_sphi);
    v8d dWeff_dVg = v8d(-2.0) * dwg;
    v8d dWeff_dVb = v8d(-2.0) * dwb * dsqrtPhis_dVb;
    {
        __mmask8 m_lt = (Weff < v8d(2.0e-8));
        if (m_lt) {
            v8d T0 = v8d(1.0) / (v8d(6.0e-8) - v8d(2.0) * Weff);
            Weff = v8_sel(m_lt, v8d(2.0e-8) * (v8d(4.0e-8) - Weff) * T0, Weff);
            v8d s = T0 * T0 * v8d(4.0e-16);
            dWeff_dVg = v8_sel(m_lt, dWeff_dVg * s, dWeff_dVg);
            dWeff_dVb = v8_sel(m_lt, dWeff_dVb * s, dWeff_dVb);
        }
    }

    v8d Rds(0.0), dRds_dVg(0.0), dRds_dVb(0.0);
    if (!rdsMod) {
        v8d prwg = v8d::load(c->prwg);
        v8d prwb = v8d::load(c->prwb);
        v8d T0 = v8d(1.0) + prwg * Vgsteff;
        v8d dT0_dVg = -prwg / (T0 * T0);
        v8d T1 = prwb * T9_sphi;
        v8d dT1_dVb = prwb * dsqrtPhis_dVb;
        v8d T2 = v8d(1.0) / T0 + T1;
        v8d sq = v8_sqrt(T2 * T2 + v8d(0.01));
        v8d T3 = T2 + sq;
        v8d dT3_dVg = v8d(1.0) + T2 / sq;
        v8d dT3_dVb = dT3_dVg * dT1_dVb;
        dT3_dVg *= dT0_dVg;
        v8d T4 = v8d::load(c->rds0) * v8d(0.5);
        Rds = v8d::load(c->rdswmin) + T3 * T4;
        dRds_dVg = T4 * dT3_dVg;
        dRds_dVb = T4 * dT3_dVb;
    }

    /* 12. Abulk */
    v8d Abulk0, dAbulk0_dVb, Abulk, dAbulk_dVg, dAbulk_dVb, Abulk_pre_keta;
    {
        v8d T9 = v8d(0.5) * k1ox * Lpe_Vb / sqrtPhis;
        v8d T1 = T9 + k2ox - k3b * Vth_NarrowW;
        v8d dT1_dVb = -T9 / sqrtPhis * dsqrtPhis_dVb;
        v8d sq_xj = v8_sqrt(v8d::load(c->xj) * Xdep);
        v8d tmp1 = Leff + v8d(2.0) * sq_xj;
        v8d T5 = Leff / tmp1;
        v8d a0 = v8d::load(c->a0);
        v8d tmp2 = a0 * T5;
        v8d T2 = tmp2 + v8d::load(c->b0_ov_wb1);
        v8d dT2_dVb = -sq_xj / (tmp1 * Xdep) * dXdep_dVb;
        v8d T7 = T5 * T5 * T5;
        Abulk0 = v8d(1.0) + T1 * T2;
        dAbulk0_dVb = T1 * tmp2 * dT2_dVb + T2 * dT1_dVb;
        v8d T8 = v8d::load(c->ags) * a0 * T7;
        dAbulk_dVg = -T1 * T8;
        Abulk = Abulk0 + dAbulk_dVg * Vgsteff;
        dAbulk_dVb = dAbulk0_dVb - T8 * Vgsteff * (dT1_dVb + v8d(3.0) * T1 * dT2_dVb);

        __mmask8 m0 = (Abulk0 < v8d(0.1));
        if (m0) {
            v8d s9 = v8d(1.0) / (v8d(3.0) - v8d(20.0) * Abulk0);
            Abulk0 = v8_sel(m0, (v8d(0.2) - Abulk0) * s9, Abulk0);
            dAbulk0_dVb = v8_sel(m0, dAbulk0_dVb * s9 * s9, dAbulk0_dVb);
        }
        __mmask8 m1 = (Abulk < v8d(0.1));
        if (m1) {
            v8d s9 = v8d(1.0) / (v8d(3.0) - v8d(20.0) * Abulk);
            Abulk = v8_sel(m1, (v8d(0.2) - Abulk) * s9, Abulk);
            v8d s10 = s9 * s9;
            dAbulk_dVb = v8_sel(m1, dAbulk_dVb * s10, dAbulk_dVb);
            dAbulk_dVg = v8_sel(m1, dAbulk_dVg * s10, dAbulk_dVg);
        }
        /* Match scalar b4v5ld.c:1909 which saves here->BSIM4v5Abulk BEFORE keta scaling */
        Abulk_pre_keta = Abulk;
        v8d keta = v8d::load(c->keta);
        v8d T2k = keta * Vbseff;
        __mmask8 mk = (T2k >= v8d(-0.9));
        v8d T0k = v8d(1.0) / v8_sel(mk, v8d(1.0) + T2k, v8d(0.8) + T2k);
        v8d T0_fin = v8_sel(mk, T0k, (v8d(17.0) + v8d(20.0) * T2k) * T0k);
        v8d dT0_k  = -keta * T0k * T0k;
        dAbulk_dVg *= T0_fin;
        dAbulk_dVb  = dAbulk_dVb * T0_fin + Abulk * dT0_k;
        dAbulk0_dVb = dAbulk0_dVb * T0_fin + Abulk0 * dT0_k;
        Abulk  *= T0_fin;
        Abulk0 *= T0_fin;
    }

    /* 13. Mobility (mobMod == 0) */
    v8d ueff, dueff_dVg, dueff_dVd, dueff_dVb;
    {
        v8d T0 = Vgsteff + Vth + Vth;
        v8d uc = v8d::load(c->uc);
        v8d ub = v8d::load(c->ub);
        v8d T2 = v8d::load(c->ua) + uc * Vbseff;
        v8d T3 = T0 / toxe;
        v8d T6 = v8d::load(c->ud) / (T3 * T3) * Vth * Vth;
        v8d T5 = T3 * (T2 + ub * T3) + T6;
        v8d T7 = v8d(-2.0) * T6 / T0;
        v8d dDen_g = (T2 + v8d(2.0) * ub * T3) / toxe + T7;
        v8d dDen_d = dDen_g * v8d(2.0) * dVth_dVd;
        v8d dDen_b = dDen_g * v8d(2.0) * dVth_dVb + uc * T3;
        __mmask8 m_ge = (T5 >= v8d(-0.8));
        v8d T9_c = v8d(1.0) / v8_sel(m_ge, v8d(1.0), v8d(7.0) + v8d(10.0) * T5);
        v8d Denomi = v8_sel(m_ge, v8d(1.0) + T5, (v8d(0.6) + T5) * T9_c);
        v8d sc = v8_sel(m_ge, v8d(1.0), T9_c * T9_c);
        dDen_g *= sc; dDen_d *= sc; dDen_b *= sc;
        ueff = v8d::load(c->u0temp) / Denomi;
        v8d T9 = -ueff / Denomi;
        dueff_dVg = T9 * dDen_g;
        dueff_dVd = T9 * dDen_d;
        dueff_dVb = T9 * dDen_b;
    }

    /* 14. Vdsat & Vdseff */
    v8d vsattemp = v8d::load(c->vsattemp);
    v8d WVCox = Weff * vsattemp * coxe;
    v8d WVCoxRds = WVCox * Rds;
    v8d Esat = v8d(2.0) * vsattemp / ueff;
    v8d EsatL = Esat * Leff;
    v8d dEsatL_dVg = (-EsatL / ueff) * dueff_dVg;
    v8d dEsatL_dVd = (-EsatL / ueff) * dueff_dVd;
    v8d dEsatL_dVb = (-EsatL / ueff) * dueff_dVb;

    v8d Lambda = v8d::load(c->a2), dLambda_dVg(0.0);
    if (c->has_a1) {
        v8d a1 = v8d::load(c->a1);
        v8d a2 = v8d::load(c->a2);
        __mmask8 m_gt = (a1 > v8d(0.0));
        __mmask8 m_lt = (a1 < v8d(0.0));
        v8d T0p = v8d(1.0) - a2;
        v8d T1p = T0p - a1 * Vgsteff - v8d(0.0001);
        v8d T2p = v8_sqrt(T1p * T1p + v8d(0.0004) * T0p);
        v8d Lp  = a2 + T0p - v8d(0.5) * (T1p + T2p);
        v8d dLp = v8d(0.5) * a1 * (v8d(1.0) + T1p / T2p);
        v8d T1n = a2 + a1 * Vgsteff - v8d(0.0001);
        v8d T2n = v8_sqrt(T1n * T1n + v8d(0.0004) * a2);
        v8d Ln  = v8d(0.5) * (T1n + T2n);
        v8d dLn = v8d(0.5) * a1 * (v8d(1.0) + T1n / T2n);
        Lambda      = v8_sel(m_gt, Lp, v8_sel(m_lt, Ln, a2));
        dLambda_dVg = v8_sel(m_gt, dLp, v8_sel(m_lt, dLn, v8d(0.0)));
    }

    v8d Vgst2Vtm = Vgsteff + v8d(2.0) * Vtm;
    __mmask8 m_rds_pos = (Rds > v8d(0.0));
    v8d invRds = v8d(1.0) / v8_sel(m_rds_pos, Rds, v8d(1.0));
    v8d tmp2_rw = v8_sel(m_rds_pos, dRds_dVg * invRds, v8d(0.0)) + dWeff_dVg / Weff;
    v8d tmp3_rw = v8_sel(m_rds_pos, dRds_dVb * invRds, v8d(0.0)) + dWeff_dVb / Weff;

    v8d tmp1_lam(0.0), Vdsat, dVdsat_dVg, dVdsat_dVd, dVdsat_dVb;
    __mmask8 m_simp = (Rds == v8d(0.0)) & (Lambda == v8d(1.0));
    if (m_simp == 0xFF) {
        v8d T0 = v8d(1.0) / (Abulk * EsatL + Vgst2Vtm);
        v8d T1 = T0 * T0;
        v8d T2 = Vgst2Vtm * T0;
        v8d T3 = EsatL * Vgst2Vtm;
        Vdsat = T3 * T0;
        v8d dT0_g = -(Abulk * dEsatL_dVg + EsatL * dAbulk_dVg + v8d(1.0)) * T1;
        v8d dT0_d = -(Abulk * dEsatL_dVd) * T1;
        v8d dT0_b = -(Abulk * dEsatL_dVb + dAbulk_dVb * EsatL) * T1;
        dVdsat_dVg = T3 * dT0_g + T2 * dEsatL_dVg + EsatL * T0;
        dVdsat_dVd = T3 * dT0_d + T2 * dEsatL_dVd;
        dVdsat_dVb = T3 * dT0_b + T2 * dEsatL_dVb;
    } else {
        v8d invL = v8d(1.0) / Lambda;
        tmp1_lam = dLambda_dVg * invL * invL;
        v8d T9 = Abulk * WVCoxRds;
        v8d T8 = Abulk * T9;
        v8d T7 = Vgst2Vtm * T9;
        v8d T6 = Vgst2Vtm * WVCoxRds;
        v8d T0 = v8d(2.0) * Abulk * (T9 - v8d(1.0) + invL);
        v8d dT0_g = v8d(2.0) * (T8 * tmp2_rw - Abulk * tmp1_lam + (v8d(2.0) * T9 + invL - v8d(1.0)) * dAbulk_dVg);
        v8d dT0_b = v8d(2.0) * (T8 * (v8d(2.0) / Abulk * dAbulk_dVb + tmp3_rw) + (invL - v8d(1.0)) * dAbulk_dVb);
        v8d T1 = Vgst2Vtm * (v8d(2.0) * invL - v8d(1.0)) + Abulk * EsatL + v8d(3.0) * T7;
        v8d dT1_g = (v8d(2.0) * invL - v8d(1.0)) - v8d(2.0) * Vgst2Vtm * tmp1_lam
                  + Abulk * dEsatL_dVg + EsatL * dAbulk_dVg + v8d(3.0) * (T9 + T7 * tmp2_rw + T6 * dAbulk_dVg);
        v8d dT1_b = Abulk * dEsatL_dVb + EsatL * dAbulk_dVb + v8d(3.0) * (T6 * dAbulk_dVb + T7 * tmp3_rw);
        v8d dT1_d = Abulk * dEsatL_dVd;
        v8d T2 = Vgst2Vtm * (EsatL + v8d(2.0) * T6);
        v8d dT2_g = EsatL + Vgst2Vtm * dEsatL_dVg + T6 * (v8d(4.0) + v8d(2.0) * Vgst2Vtm * tmp2_rw);
        v8d dT2_b = Vgst2Vtm * (dEsatL_dVb + v8d(2.0) * T6 * tmp3_rw);
        v8d dT2_d = Vgst2Vtm * dEsatL_dVd;
        v8d T3 = v8_sqrt(T1 * T1 - v8d(2.0) * T0 * T2);
        v8d T0_s = v8_sel(m_simp, v8d(1.0), T0);
        v8d T3_s = v8_sel(m_simp, v8d(1.0), T3);
        Vdsat = (T1 - T3_s) / T0_s;
        dVdsat_dVg = (dT1_g - (T1 * dT1_g - dT0_g * T2 - T0_s * dT2_g) / T3_s - Vdsat * dT0_g) / T0_s;
        dVdsat_dVb = (dT1_b - (T1 * dT1_b - dT0_b * T2 - T0_s * dT2_b) / T3_s - Vdsat * dT0_b) / T0_s;
        dVdsat_dVd = (dT1_d - (T1 * dT1_d - T0_s * dT2_d) / T3_s) / T0_s;
        if (m_simp) {
            v8d s0 = v8d(1.0) / (Abulk * EsatL + Vgst2Vtm);
            v8d s1 = s0 * s0;
            v8d s2 = Vgst2Vtm * s0;
            v8d s3 = EsatL * Vgst2Vtm;
            v8d ds0_g = -(Abulk * dEsatL_dVg + EsatL * dAbulk_dVg + v8d(1.0)) * s1;
            v8d ds0_d = -(Abulk * dEsatL_dVd) * s1;
            v8d ds0_b = -(Abulk * dEsatL_dVb + dAbulk_dVb * EsatL) * s1;
            Vdsat      = v8_sel(m_simp, s3 * s0, Vdsat);
            dVdsat_dVg = v8_sel(m_simp, s3 * ds0_g + s2 * dEsatL_dVg + EsatL * s0, dVdsat_dVg);
            dVdsat_dVd = v8_sel(m_simp, s3 * ds0_d + s2 * dEsatL_dVd, dVdsat_dVd);
            dVdsat_dVb = v8_sel(m_simp, s3 * ds0_b + s2 * dEsatL_dVb, dVdsat_dVb);
            tmp1_lam   = v8_sel(m_simp, v8d(0.0), tmp1_lam);
        }
    }

    v8d Vdseff, dVdseff_dVg, dVdseff_dVd, dVdseff_dVb;
    {
        v8d delta_p = v8d::load(c->delta);
        v8d T1 = Vdsat - Vds - delta_p;
        v8d dT1_g = dVdsat_dVg, dT1_d = dVdsat_dVd - v8d(1.0), dT1_b = dVdsat_dVb;
        v8d T2 = v8_sqrt(T1 * T1 + v8d(4.0) * delta_p * Vdsat);
        v8d T0 = T1 / T2;
        v8d T9 = v8d(2.0) * delta_p;
        v8d T3 = T9 / T2;
        v8d dT2_g = T0 * dT1_g + T3 * dVdsat_dVg;
        v8d dT2_d = T0 * dT1_d + T3 * dVdsat_dVd;
        v8d dT2_b = T0 * dT1_b + T3 * dVdsat_dVb;
        __mmask8 m_ge = (T1 >= v8d(0.0));
        v8d inv_d = v8d(1.0) / v8_sel(m_ge, v8d(1.0), T2 - T1);
        v8d T4 = T9 * inv_d;
        v8d T5 = v8d(1.0) - T4;
        v8d T6 = Vdsat * T4 * inv_d;
        Vdseff      = v8_sel(m_ge, Vdsat - v8d(0.5) * (T1 + T2), Vdsat * T5);
        dVdseff_dVg = v8_sel(m_ge, dVdsat_dVg - v8d(0.5) * (dT1_g + dT2_g), dVdsat_dVg * T5 + T6 * (dT2_g - dT1_g));
        dVdseff_dVd = v8_sel(m_ge, dVdsat_dVd - v8d(0.5) * (dT1_d + dT2_d), dVdsat_dVd * T5 + T6 * (dT2_d - dT1_d));
        dVdseff_dVb = v8_sel(m_ge, dVdsat_dVb - v8d(0.5) * (dT1_b + dT2_b), dVdsat_dVb * T5 + T6 * (dT2_b - dT1_b));
        __mmask8 m_z = (Vds == v8d(0.0));
        Vdseff      = v8_sel(m_z, v8d(0.0), v8_min(Vds, Vdseff));
        dVdseff_dVg = v8_sel(m_z, v8d(0.0), dVdseff_dVg);
        dVdseff_dVb = v8_sel(m_z, v8d(0.0), dVdseff_dVb);
    }
    v8d diffVds = Vds - Vdseff;

    /* 15. Vasat */
    v8d Vasat, dVasat_dVg, dVasat_dVb, dVasat_dVd;
    {
        v8d tmp4 = v8d(1.0) - v8d(0.5) * Abulk * Vdsat / Vgst2Vtm;
        v8d T9 = WVCoxRds * Vgsteff;
        v8d T8 = T9 / Vgst2Vtm;
        v8d T0 = EsatL + Vdsat + v8d(2.0) * T9 * tmp4;
        v8d T7 = v8d(2.0) * WVCoxRds * tmp4;
        v8d dT0_g = dEsatL_dVg + dVdsat_dVg + T7 * (v8d(1.0) + tmp2_rw * Vgsteff)
                  - T8 * (Abulk * dVdsat_dVg - Abulk * Vdsat / Vgst2Vtm + Vdsat * dAbulk_dVg);
        v8d dT0_b = dEsatL_dVb + dVdsat_dVb + T7 * tmp3_rw * Vgsteff
                  - T8 * (dAbulk_dVb * Vdsat + Abulk * dVdsat_dVb);
        v8d dT0_d = dEsatL_dVd + dVdsat_dVd - T8 * Abulk * dVdsat_dVd;
        v8d T9b = WVCoxRds * Abulk;
        v8d T1  = v8d(2.0) / Lambda - v8d(1.0) + T9b;
        v8d dT1_g = v8d(-2.0) * tmp1_lam + WVCoxRds * (Abulk * tmp2_rw + dAbulk_dVg);
        v8d dT1_b = dAbulk_dVb * WVCoxRds + T9b * tmp3_rw;
        Vasat      = T0 / T1;
        dVasat_dVg = (dT0_g - Vasat * dT1_g) / T1;
        dVasat_dVb = (dT0_b - Vasat * dT1_b) / T1;
        dVasat_dVd = dT0_d / T1;
    }

    /* 16. Idl (contains exp(0.7 * log(T0))) */
    v8d toxp = v8d::load(c->toxp);
    v8d coxp = v8d::load(c->coxp);
    v8d Idl, dIdl_dVg, dIdl_dVd, dIdl_dVb;
    v8d Coxeff_iv(0.0);
    {
        v8d tmp2 = v8d(2.0e8) * toxp;
        v8d dT0_g = v8d(1.0) / tmp2;
        v8d T0 = (Vgsteff + v8d::load(c->vtfbphi2)) * dT0_g;
        v8d tmp3 = v8_exp_safe(v8d(0.7) * v8_log_safe(T0));
        v8d T1 = v8d(1.0) + tmp3;
        v8d T2 = v8d(0.7) * tmp3 / T0;
        v8d Tcen = v8d(1.9e-9) / T1;
        v8d dTcen_g = -Tcen * T2 * dT0_g / T1;
        v8d Coxeff = v8d(EPSSI) * coxp / (v8d(EPSSI) + coxp * Tcen);
        Coxeff_iv = Coxeff;
        v8d dCoxeff_g = -Coxeff * Coxeff * dTcen_g / v8d(EPSSI);
        v8d CoxeffWovL = Coxeff * Weff / Leff;
        v8d beta = ueff * CoxeffWovL;
        v8d T3 = ueff / Leff;
        v8d dbeta_g = CoxeffWovL * dueff_dVg + T3 * (Weff * dCoxeff_g + Coxeff * dWeff_dVg);
        v8d dbeta_d = CoxeffWovL * dueff_dVd;
        v8d dbeta_b = CoxeffWovL * dueff_dVb + T3 * Coxeff * dWeff_dVb;

        v8d Abov = Abulk / Vgst2Vtm;
        v8d T0f = v8d(1.0) - v8d(0.5) * Vdseff * Abov;
        v8d dT0f_g = v8d(-0.5) * (Abulk * dVdseff_dVg - Abulk * Vdseff / Vgst2Vtm + Vdseff * dAbulk_dVg) / Vgst2Vtm;
        v8d dT0f_d = v8d(-0.5) * Abulk * dVdseff_dVd / Vgst2Vtm;
        v8d dT0f_b = v8d(-0.5) * (Abulk * dVdseff_dVb + dAbulk_dVb * Vdseff) / Vgst2Vtm;
        v8d fgche1 = Vgsteff * T0f;
        v8d dfg1_g = Vgsteff * dT0f_g + T0f;
        v8d dfg1_d = Vgsteff * dT0f_d;
        v8d dfg1_b = Vgsteff * dT0f_b;

        v8d T9f = Vdseff / EsatL;
        v8d fgche2 = v8d(1.0) + T9f;
        v8d dfg2_g = (dVdseff_dVg - T9f * dEsatL_dVg) / EsatL;
        v8d dfg2_d = (dVdseff_dVd - T9f * dEsatL_dVd) / EsatL;
        v8d dfg2_b = (dVdseff_dVb - T9f * dEsatL_dVb) / EsatL;

        v8d gche = beta * fgche1 / fgche2;
        v8d dgche_g = (beta * dfg1_g + fgche1 * dbeta_g - gche * dfg2_g) / fgche2;
        v8d dgche_d = (beta * dfg1_d + fgche1 * dbeta_d - gche * dfg2_d) / fgche2;
        v8d dgche_b = (beta * dfg1_b + fgche1 * dbeta_b - gche * dfg2_b) / fgche2;

        v8d T0r = v8d(1.0) + gche * Rds;
        Idl = gche / T0r;
        v8d T1r = (v8d(1.0) - Idl * Rds) / T0r;
        v8d T2r = Idl * Idl;
        dIdl_dVg = T1r * dgche_g - T2r * dRds_dVg;
        dIdl_dVd = T1r * dgche_d;
        dIdl_dVb = T1r * dgche_b - T2r * dRds_dVb;
    }

    /* 17. FP, PvagTerm, VACLM, VADIBL, VADITS, VASCBE */
    v8d FP(1.0), dFP_dVg(0.0);
    if (c->has_fprout) {
        v8d fp_l = v8d::load(c->fprout_sqrtL);
        __mmask8 mf = (fp_l > v8d(0.0));
        v8d T9 = fp_l / Vgst2Vtm;
        v8d FP_c = v8d(1.0) / (v8d(1.0) + T9);
        FP      = v8_sel(mf, FP_c, v8d(1.0));
        dFP_dVg = v8_sel(mf, FP_c * FP_c * T9 / Vgst2Vtm, v8d(0.0));
    }

    v8d PvagTerm, dPvag_g, dPvag_b, dPvag_d;
    {
        v8d T8 = v8d::load(c->pvag) / EsatL;
        v8d T9 = T8 * Vgsteff;
        __mmask8 mg = (T9 > v8d(-0.9));
        v8d T4 = v8d(1.0) / v8_sel(mg, v8d(1.0), v8d(17.0) + v8d(20.0) * T9);
        v8d sc = v8_sel(mg, v8d(1.0), T4 * T4);
        PvagTerm = v8_sel(mg, v8d(1.0) + T9, (v8d(0.8) + T9) * T4);
        dPvag_g  = T8 * (v8d(1.0) - Vgsteff * dEsatL_dVg / EsatL) * sc;
        v8d fac  = -T9 * sc / EsatL;
        dPvag_b  = fac * dEsatL_dVb;
        dPvag_d  = fac * dEsatL_dVd;
    }

    v8d Cclm, dCclm_g, dCclm_b, dCclm_d, VACLM, dVACLM_g, dVACLM_b, dVACLM_d;
    {
        v8d pclm = v8d::load(c->pclm);
        v8d litl = v8d::load(c->litl);
        __mmask8 mc = (pclm > v8d(MIN_EXP)) & (diffVds > v8d(1.0e-10));
        v8d T0 = v8d(1.0) + Rds * Idl;
        v8d dT0_g = dRds_dVg * Idl + Rds * dIdl_dVg;
        v8d dT0_d = Rds * dIdl_dVd;
        v8d dT0_b = dRds_dVb * Idl + Rds * dIdl_dVb;
        v8d T2 = Vdsat / Esat;
        v8d T1 = Leff + T2;
        v8d dT1_g = (dVdsat_dVg - T2 * dEsatL_dVg / Leff) / Esat;
        v8d dT1_d = (dVdsat_dVd - T2 * dEsatL_dVd / Leff) / Esat;
        v8d dT1_b = (dVdsat_dVb - T2 * dEsatL_dVb / Leff) / Esat;
        v8d den = v8_sel(mc, pclm * litl, v8d(1.0));
        v8d Cc = FP * PvagTerm * T0 * T1 / den;
        v8d dCc_g = Cc * (dFP_dVg / FP + dPvag_g / PvagTerm + dT0_g / T0 + dT1_g / T1);
        v8d dCc_b = Cc * (dPvag_b / PvagTerm + dT0_b / T0 + dT1_b / T1);
        v8d dCc_d = Cc * (dPvag_d / PvagTerm + dT0_d / T0 + dT1_d / T1);
        Cclm    = v8_sel(mc, Cc, v8d(MAX_EXP));
        dCclm_g = v8_sel(mc, dCc_g, v8d(0.0));
        dCclm_b = v8_sel(mc, dCc_b, v8d(0.0));
        dCclm_d = v8_sel(mc, dCc_d, v8d(0.0));
        VACLM    = v8_sel(mc, Cc * diffVds, v8d(MAX_EXP));
        dVACLM_g = v8_sel(mc, dCc_g * diffVds - dVdseff_dVg * Cc, v8d(0.0));
        dVACLM_b = v8_sel(mc, dCc_b * diffVds - dVdseff_dVb * Cc, v8d(0.0));
        dVACLM_d = v8_sel(mc, dCc_d * diffVds + (v8d(1.0) - dVdseff_dVd) * Cc, v8d(0.0));
    }

    v8d VADIBL, dVADIBL_g, dVADIBL_b, dVADIBL_d;
    {
        v8d thetaRout = v8d::load(c->thetaRout);
        __mmask8 md = (thetaRout > v8d(MIN_EXP));
        v8d T8 = Abulk * Vdsat;
        v8d T0 = Vgst2Vtm * T8;
        v8d dT0_g = Vgst2Vtm * Abulk * dVdsat_dVg + T8 + Vgst2Vtm * Vdsat * dAbulk_dVg;
        v8d dT0_b = Vgst2Vtm * (dAbulk_dVb * Vdsat + Abulk * dVdsat_dVb);
        v8d dT0_d = Vgst2Vtm * Abulk * dVdsat_dVd;
        v8d T1 = Vgst2Vtm + T8;
        v8d dT1_g = v8d(1.0) + Abulk * dVdsat_dVg + Vdsat * dAbulk_dVg;
        v8d dT1_b = Abulk * dVdsat_dVb + dAbulk_dVb * Vdsat;
        v8d dT1_d = Abulk * dVdsat_dVd;
        v8d T9 = T1 * T1;
        v8d T2 = v8_sel(md, thetaRout, v8d(1.0));
        v8d vd = (Vgst2Vtm - T0 / T1) / T2;
        v8d dvd_g = (v8d(1.0) - dT0_g / T1 + T0 * dT1_g / T9) / T2;
        v8d dvd_b = (-dT0_b / T1 + T0 * dT1_b / T9) / T2;
        v8d dvd_d = (-dT0_d / T1 + T0 * dT1_d / T9) / T2;

        v8d pdiblb = v8d::load(c->pdiblb);
        v8d T7 = pdiblb * Vbseff;
        __mmask8 mg = (T7 >= v8d(-0.9));
        v8d T4 = v8d(1.0) / v8_sel(mg, v8d(1.0) + T7, v8d(0.8) + T7);
        v8d T3 = v8_sel(mg, T4, (v8d(17.0) + v8d(20.0) * T7) * T4);
        v8d vd_post = vd * T3;
        dvd_g *= T3;
        dvd_b = v8_sel(mg, (dvd_b - vd_post * pdiblb) * T3, dvd_b * T3 - vd * pdiblb * T4 * T4);
        dvd_d *= T3;
        vd = vd_post;

        dVADIBL_g = v8_sel(md, dvd_g * PvagTerm + vd * dPvag_g, v8d(0.0));
        dVADIBL_b = v8_sel(md, dvd_b * PvagTerm + vd * dPvag_b, v8d(0.0));
        dVADIBL_d = v8_sel(md, dvd_d * PvagTerm + vd * dPvag_d, v8d(0.0));
        VADIBL    = v8_sel(md, vd * PvagTerm, v8d(MAX_EXP));
    }

    v8d Va = Vasat + VACLM;
    v8d dVa_g = dVasat_dVg + dVACLM_g;
    v8d dVa_b = dVasat_dVb + dVACLM_b;
    v8d dVa_d = dVasat_dVd + dVACLM_d;

    v8d VADITS(MAX_EXP), dVADITS_g(0.0), dVADITS_d(0.0);
    if (c->has_pdits) {
        v8d pditsd = v8d::load(c->pditsd);
        v8d pdits  = v8d::load(c->pdits);
        v8d pditsl = v8d::load(c->pditsl);
        v8d T0 = pditsd * Vds;
        __mmask8 m_hi = (T0 > v8d(EXP_THRESHOLD));
        v8d T1 = v8_sel(m_hi, v8d(MAX_EXP), v8_exp_m(~m_hi, T0, v8d(1.0)));
        v8d dT1_d = v8_sel(m_hi, v8d(0.0), T1 * pditsd);
        __mmask8 mp = (pdits > v8d(MIN_EXP));
        v8d pd_s = v8_sel(mp, pdits, v8d(1.0));
        v8d T2 = v8d(1.0) + pditsl * Leff;
        v8d v_pre = (v8d(1.0) + T2 * T1) / pd_s;
        VADITS    = v8_sel(mp, v_pre * FP, v8d(MAX_EXP));
        dVADITS_g = v8_sel(mp, v_pre * dFP_dVg, v8d(0.0));
        dVADITS_d = v8_sel(mp, FP * T2 * dT1_d / pd_s, v8d(0.0));
    }

    v8d VASCBE(MAX_EXP), dVASCBE_g(0.0), dVASCBE_d(0.0), dVASCBE_b(0.0);
    if (c->has_pscbe2) {
        v8d pscbe1 = v8d::load(c->pscbe1);
        v8d pscbe2 = v8d::load(c->pscbe2);
        v8d litl   = v8d::load(c->litl);
        __mmask8 mp2 = (pscbe2 > v8d(0.0));
        __mmask8 m_act = mp2 & (diffVds > pscbe1 * litl / v8d(EXP_THRESHOLD));
        v8d p2s = v8_sel(mp2, pscbe2, v8d(1.0));
        v8d d_s = v8_sel(m_act, diffVds, v8d(1.0));
        v8d T0 = pscbe1 * litl / d_s;
        v8d va = Leff * v8_exp_m(m_act, T0, v8d(1.0)) / p2s;
        v8d T1 = T0 * va / d_s;
        VASCBE    = v8_sel(m_act, va, v8_sel(mp2, v8d(MAX_EXP) * Leff / p2s, v8d(MAX_EXP)));
        dVASCBE_g = v8_sel(m_act, T1 * dVdseff_dVg, v8d(0.0));
        dVASCBE_d = v8_sel(m_act, -T1 * (v8d(1.0) - dVdseff_dVd), v8d(0.0));
        dVASCBE_b = v8_sel(m_act, T1 * dVdseff_dVb, v8d(0.0));
    }

    /* 18. DIBL + DITS + CLM -> Idsa */
    v8d Idsa, dIdsa_g, dIdsa_d, dIdsa_b;
    {
        v8d T9 = diffVds / VADIBL;
        v8d T0 = v8d(1.0) + T9;
        Idsa    = Idl * T0;
        dIdsa_g = T0 * dIdl_dVg - Idl * (dVdseff_dVg + T9 * dVADIBL_g) / VADIBL;
        dIdsa_d = T0 * dIdl_dVd + Idl * (v8d(1.0) - dVdseff_dVd - T9 * dVADIBL_d) / VADIBL;
        dIdsa_b = T0 * dIdl_dVb - Idl * (dVdseff_dVb + T9 * dVADIBL_b) / VADIBL;

        T9 = diffVds / VADITS;
        T0 = v8d(1.0) + T9;
        dIdsa_g = T0 * dIdsa_g - Idsa * (dVdseff_dVg + T9 * dVADITS_g) / VADITS;
        dIdsa_d = T0 * dIdsa_d + Idsa * (v8d(1.0) - dVdseff_dVd - T9 * dVADITS_d) / VADITS;
        dIdsa_b = T0 * dIdsa_b - Idsa * dVdseff_dVb / VADITS;
        Idsa *= T0;

        v8d T0l = v8_log_safe(Va / Vasat);
        v8d dT0_g = dVa_g / Va - dVasat_dVg / Vasat;
        v8d dT0_b = dVa_b / Va - dVasat_dVb / Vasat;
        v8d dT0_d = dVa_d / Va - dVasat_dVd / Vasat;
        v8d T1l = T0l / Cclm;
        v8d T9l = v8d(1.0) + T1l;
        v8d dT9_g = (dT0_g - T1l * dCclm_g) / Cclm;
        v8d dT9_b = (dT0_b - T1l * dCclm_b) / Cclm;
        v8d dT9_d = (dT0_d - T1l * dCclm_d) / Cclm;
        dIdsa_g = dIdsa_g * T9l + Idsa * dT9_g;
        dIdsa_b = dIdsa_b * T9l + Idsa * dT9_b;
        dIdsa_d = dIdsa_d * T9l + Idsa * dT9_d;
        Idsa *= T9l;
    }

    /* 19. Substrate current Isub */
    v8d Isub(0.0), Gbg(0.0), Gbd(0.0), Gbb(0.0);
    if (c->has_isub) {
        v8d T2 = v8d::load(c->alpha_eff);
        v8d beta0 = v8d::load(c->beta0);
        __mmask8 ms = (T2 > v8d(0.0));
        __mmask8 m_hi = ms & (diffVds > beta0 / v8d(EXP_THRESHOLD));
        v8d d_s = v8_sel(m_hi, diffVds, v8d(1.0));
        v8d T0  = -beta0 / d_s;
        v8d T1_a = T2 * d_s * v8_exp_m(m_hi, T0, v8d(1.0));
        v8d T3_a = T1_a / d_s * (T0 - v8d(1.0));
        v8d T3_b = T2 * v8d(MIN_EXP);
        v8d T1_b = T3_b * diffVds;
        v8d T1    = v8_sel(m_hi, T1_a, T1_b);
        v8d dT1_g = v8_sel(m_hi, T3_a * dVdseff_dVg, -T3_b * dVdseff_dVg);
        v8d dT1_d = v8_sel(m_hi, T3_a * (dVdseff_dVd - v8d(1.0)), T3_b * (v8d(1.0) - dVdseff_dVd));
        v8d dT1_b = v8_sel(m_hi, T3_a * dVdseff_dVb, -T3_b * dVdseff_dVb);
        v8d T4 = Idsa * Vdseff;
        v8d isub_c = T1 * T4;
        v8d gbg_c = T1 * (dIdsa_g * Vdseff + Idsa * dVdseff_dVg) + T4 * dT1_g;
        v8d gbd_c = T1 * (dIdsa_d * Vdseff + Idsa * dVdseff_dVd) + T4 * dT1_d;
        v8d gbb_c = T1 * (dIdsa_b * Vdseff + Idsa * dVdseff_dVb) + T4 * dT1_b;
        gbd_c += gbg_c * dVgsteff_dVd;
        gbb_c += gbg_c * dVgsteff_dVb;
        gbg_c *= dVgsteff_dVg;
        gbb_c *= dVbseff_dVb;
        Isub = v8_sel(ms, isub_c, v8d(0.0));
        Gbg  = v8_sel(ms, gbg_c,  v8d(0.0));
        Gbd  = v8_sel(ms, gbd_c,  v8d(0.0));
        Gbb  = v8_sel(ms, gbb_c,  v8d(0.0));
    }

    /* 20. SCBE -> Ids, Gm, Gds, Gmb, cdrain */
    v8d Ids, Gm, Gds, Gmb, cdrain;
    {
        v8d T9 = diffVds / VASCBE;
        v8d T0 = v8d(1.0) + T9;
        Ids = Idsa * T0;
        v8d gm0  = T0 * dIdsa_g - Idsa * (dVdseff_dVg + T9 * dVASCBE_g) / VASCBE;
        v8d gds0 = T0 * dIdsa_d + Idsa * (v8d(1.0) - dVdseff_dVd - T9 * dVASCBE_d) / VASCBE;
        v8d gmb0 = T0 * dIdsa_b - Idsa * (dVdseff_dVb + T9 * dVASCBE_b) / VASCBE;
        v8d tmp1 = gds0 + gm0 * dVgsteff_dVd;
        v8d tmp2 = gmb0 + gm0 * dVgsteff_dVb;
        Gm  = (Ids * dVdseff_dVg + Vdseff * gm0) * dVgsteff_dVg;
        Gds = Ids * (dVdseff_dVd + dVdseff_dVg * dVgsteff_dVd) + Vdseff * tmp1;
        Gmb = (Ids * (dVdseff_dVb + dVdseff_dVg * dVgsteff_dVb) + Vdseff * tmp2) * dVbseff_dVb;
        cdrain = Ids * Vdseff;
    }

    /* 21. External bias-dependent S/D resistance (rdsMod == 1) */
    v8d gstot(0.0), gstotd(0.0), gstotg(0.0), gstots(0.0), gstotb(0.0);
    v8d gdtot(0.0), gdtotd(0.0), gdtotg(0.0), gdtots(0.0), gdtotb(0.0);
    if (rdsMod) {
        v8d vfbsd = v8d::load(c->vfbsd);
        v8d prwg  = v8d::load(c->prwg);
        v8d prwb  = v8d::load(c->prwb);
        /* Rs(V) */
        v8d T0 = vgs - vfbsd;
        v8d T1 = v8_sqrt(T0 * T0 + v8d(1.0e-4));
        v8d ve = v8d(0.5) * (T0 + T1);
        v8d dve = ve / T1;
        T0 = v8d(1.0) + prwg * ve;
        v8d dT0_g = -prwg / (T0 * T0) * dve;
        T1 = -prwb * vbs;
        v8d T2 = v8d(1.0) / T0 + T1;
        v8d sq = v8_sqrt(T2 * T2 + v8d(0.01));
        v8d T3 = T2 + sq;
        v8d dT3_g = T3 / sq;
        v8d dT3_b = dT3_g * (-prwb);
        dT3_g *= dT0_g;
        v8d T4 = v8d::load(c->rs0) * v8d(0.5);
        v8d Rs = v8d::load(c->rswmin) + T3 * T4;
        v8d sCond = v8d::load(c->sourceCond);
        gstot = sCond / (v8d(1.0) + sCond * Rs);
        v8d mgs2 = -gstot * gstot;
        v8d dg_g = mgs2 * T4 * dT3_g;
        v8d dg_b = mgs2 * T4 * dT3_b;
        v8d dg_s = -(dg_g + dg_b);
        gstotd = v8d(0.0);
        gstotg = vses * dg_g;
        gstots = vses * dg_s;
        gstotb = vses * dg_b;

        /* Rd(V) */
        T0 = vgd - vfbsd;
        T1 = v8_sqrt(T0 * T0 + v8d(1.0e-4));
        ve = v8d(0.5) * (T0 + T1);
        dve = ve / T1;
        T0 = v8d(1.0) + prwg * ve;
        dT0_g = -prwg / (T0 * T0) * dve;
        T1 = -prwb * vbd;
        T2 = v8d(1.0) / T0 + T1;
        sq = v8_sqrt(T2 * T2 + v8d(0.01));
        T3 = T2 + sq;
        dT3_g = T3 / sq;
        dT3_b = dT3_g * (-prwb);
        dT3_g *= dT0_g;
        T4 = v8d::load(c->rd0) * v8d(0.5);
        v8d Rd = v8d::load(c->rdwmin) + T3 * T4;
        v8d dCond = v8d::load(c->drainCond);
        gdtot = dCond / (v8d(1.0) + dCond * Rd);
        v8d mgd2 = -gdtot * gdtot;
        v8d dd_g = mgd2 * T4 * dT3_g;
        v8d dd_b = mgd2 * T4 * dT3_b;
        v8d dd_d = -(dd_g + dd_b);
        v8d vded = vdes - vds;
        gdtotd = vded * dd_d;
        gdtotg = vded * dd_g;
        gdtots = v8d(0.0);
        gdtotb = vded * dd_b;
    }

    /* 22. GIDL & GISL (only if chunk has_gidl) */
    v8d Igidl(0.0), Ggidld(0.0), Ggidlg(0.0), Ggidlb(0.0);
    v8d Igisl(0.0), Ggisls(0.0), Ggislg(0.0), Ggislb(0.0);
    if (c->has_gidl) {
        v8d ag = v8d::load(c->agidl);
        v8d aw = v8d::load(c->agidl_weffCJ);
        v8d bg = v8d::load(c->bgidl);
        v8d cg = v8d::load(c->cgidl);
        v8d eg = v8d::load(c->egidl);
        v8d T0 = v8d(3.0) * toxe;
        v8d invT0 = v8d(1.0) / T0;
        auto do_gidl = [&](v8d vd_sign, v8d ve, v8d dve, v8d vbj, v8d &Iout, v8d &Gd, v8d &Gg, v8d &Gb) {
            v8d T1 = (vd_sign - ve - eg) * invT0;
            __mmask8 m_ok = (ag > v8d(0.0)) & (bg > v8d(0.0)) & (T1 > v8d(0.0)) & (cg > v8d(0.0)) & (vbj <= v8d(0.0));
            if (!m_ok) return;
            v8d T1s = v8_sel(m_ok, T1, v8d(1.0));
            v8d dT1_g = -dve * invT0;
            v8d T2 = bg / T1s;
            __mmask8 m_lt = (T2 < v8d(100.0));
            v8d Ig_a = aw * T1s * v8_exp_m(m_ok & m_lt, -T2, v8d(1.0));
            v8d T3_a = Ig_a * (v8d(1.0) + T2) / T1s;
            v8d Ig_b0 = aw * v8d(3.720075976e-44);
            v8d Ig = v8_sel(m_lt, Ig_a, Ig_b0 * T1s);
            v8d gd = v8_sel(m_lt, T3_a * invT0, Ig_b0 * invT0);
            v8d gg = v8_sel(m_lt, T3_a * dT1_g, Ig_b0 * dT1_g);
            v8d T4 = vbj * vbj;
            v8d T5 = -vbj * T4;
            v8d T6 = cg + T5;
            v8d T7 = T5 / T6;
            v8d T8 = v8d(3.0) * cg * T4 / (T6 * T6);
            Gd   = v8_sel(m_ok, gd * T7 + Ig * T8, v8d(0.0));
            Gg   = v8_sel(m_ok, gg * T7, v8d(0.0));
            Gb   = v8_sel(m_ok, -Ig * T8, v8d(0.0));
            Iout = v8_sel(m_ok, Ig * T7, v8d(0.0));
        };
        do_gidl(vds,  vgs_eff, dvgs_eff_dvg, vbd, Igidl, Ggidld, Ggidlg, Ggidlb);
        do_gidl(-vds, vgd_eff, dvgd_eff_dvg, vbs, Igisl, Ggisls, Ggislg, Ggislb);
    }

    /* 23. Gate tunneling (igcMod == 1 / igbMod == 1) */
    v8d Igcs(0.0), gIgcsg(0.0), gIgcsd(0.0), gIgcsb(0.0);
    v8d Igcd(0.0), gIgcdg(0.0), gIgcdd(0.0), gIgcdb(0.0);
    v8d Igs(0.0),  gIgsg(0.0),  gIgss(0.0);
    v8d Igd(0.0),  gIgdg(0.0),  gIgdd(0.0);
    v8d Igb(0.0),  gIgbg(0.0),  gIgbd(0.0),  gIgbb(0.0);
    if (igcMod || igbMod) {
        v8d Vfb = v8d::load(c->vfbzb);
        v8d V3 = Vfb - Vgs_eff + Vbseff - v8d(DELTA_3);
        __mmask8 m_fble = (Vfb <= v8d(0.0));
        v8d T0 = v8_sqrt(V3 * V3 + v8_sel(m_fble, v8d(-4.0 * DELTA_3) * Vfb, v8d(4.0 * DELTA_3) * Vfb));
        v8d T1 = v8d(0.5) * (v8d(1.0) + V3 / T0);
        v8d Vfbeff = Vfb - v8d(0.5) * (V3 + T0);
        v8d dVfbeff_g = T1 * dVgs_eff_dVg;
        v8d dVfbeff_b = -T1;
        v8d Voxacc = Vfb - Vfbeff;
        __mmask8 m_vn = (Voxacc < v8d(0.0));
        Voxacc = v8_sel(m_vn, v8d(0.0), Voxacc);
        v8d dVoxacc_g = v8_sel(m_vn, v8d(0.0), -dVfbeff_g);
        v8d dVoxacc_b = v8_sel(m_vn, v8d(0.0), -dVfbeff_b);

        v8d k0 = v8d(0.5) * k1ox;
        v8d T3 = Vgs_eff - Vfbeff - Vbseff - Vgsteff;
        __mmask8 mk0 = (k1ox == v8d(0.0));
        __mmask8 mt3 = (T3 < v8d(0.0));
        v8d T1s = v8_sqrt(k0 * k0 + v8_sel(mt3, v8d(0.0), T3));
        v8d T2s = k0 / v8_sel(mk0 | mt3, v8d(1.0), T1s);
        v8d Voxdepinv = v8_sel(mk0, v8d(0.0), v8_sel(mt3, -T3, k1ox * (T1s - k0))) + Vgsteff;
        v8d dVd_g = v8_sel(mk0, v8d(0.0), v8_sel(mt3, -dVgs_eff_dVg + dVfbeff_g + dVgsteff_dVg, T2s * (dVgs_eff_dVg - dVfbeff_g - dVgsteff_dVg))) + dVgsteff_dVg;
        v8d dVd_d = v8_sel(mk0, v8d(0.0), v8_sel(mt3, dVgsteff_dVd, -T2s * dVgsteff_dVd)) + dVgsteff_dVd;
        v8d dVd_b = v8_sel(mk0, v8d(0.0), v8_sel(mt3, dVfbeff_b + v8d(1.0) + dVgsteff_dVb, -T2s * (dVfbeff_b + v8d(1.0) + dVgsteff_dVb))) + dVgsteff_dVb;

        if (igcMod) {
            v8d T0n = Vtm * v8d::load(c->nigc);
            v8d Vx = (Vgs_eff - v8d::load(c->type_vth0)) / T0n;
            __mmask8 m_hi = (Vx > v8d(EXP_THRESHOLD));
            __mmask8 m_lo = (Vx < v8d(-EXP_THRESHOLD));
            __mmask8 m_vx = ~(m_hi | m_lo);
            v8d eVx = v8_exp_m(m_vx, Vx, v8d(1.0));
            v8d Vaux = v8_sel(m_hi, Vgs_eff - v8d::load(c->type_vth0),
                       v8_sel(m_lo, T0n * v8d(std::log(1.0 + MIN_EXP)), T0n * v8_log_m(m_vx, v8d(1.0) + eVx, v8d(0.0))));
            v8d dVaux_g = v8_sel(m_hi, dVgs_eff_dVg,
                          v8_sel(m_lo, v8d(0.0), (eVx / (v8d(1.0) + eVx)) * dVgs_eff_dVg));

            v8d T2 = Vgs_eff * Vaux;
            v8d dT2_g = dVgs_eff_dVg * Vaux + Vgs_eff * dVaux_g;

            v8d T11 = v8d::load(c->Aechvb);
            v8d T12 = v8d::load(c->Bechvb);
            v8d aigc = v8d::load(c->aigc), bigc = v8d::load(c->bigc), cigc = v8d::load(c->cigc);
            v8d T3c = aigc * cigc - bigc;
            v8d T4c = bigc * cigc;
            v8d T5  = T12 * (aigc + T3c * Voxdepinv - T4c * Voxdepinv * Voxdepinv);
            __mmask8 m5hi = (T5 > v8d(EXP_THRESHOLD));
            __mmask8 m5lo = (T5 < v8d(-EXP_THRESHOLD));
            v8d T6_m = v8_exp_m(~(m5hi | m5lo), T5, v8d(1.0));
            v8d dT6_fac = T6_m * T12 * (T3c - v8d(2.0) * T4c * Voxdepinv);
            v8d T6    = v8_sel(m5hi, v8d(MAX_EXP), v8_sel(m5lo, v8d(MIN_EXP), T6_m));
            v8d dT6_g = v8_sel(m5hi | m5lo, v8d(0.0), dT6_fac * dVd_g);
            v8d dT6_d = v8_sel(m5hi | m5lo, v8d(0.0), dT6_fac * dVd_d);
            v8d dT6_b = v8_sel(m5hi | m5lo, v8d(0.0), dT6_fac * dVd_b);

            v8d Igc   = T11 * T2 * T6;
            v8d dIgc_g = T11 * (T2 * dT6_g + T6 * dT2_g);
            v8d dIgc_d = T11 * (T2 * dT6_d);
            v8d dIgc_b = T11 * (T2 * dT6_b);

            v8d Pigcd, dPigcd_g(0.0), dPigcd_d(0.0), dPigcd_b(0.0);
            if (c->pigcd_given) {
                Pigcd = v8d::load(c->pigcd);
            } else {
                v8d p11 = T12 * toxe;
                v8d p12 = Vgsteff + v8d(1.0e-20);
                v8d p13 = p11 / (p12 * p12);
                v8d p14 = -p13 / p12;
                Pigcd = p13 * (v8d(1.0) - v8d(0.5) * Vdseff / p12);
                dPigcd_g = p14 * (v8d(2.0) + v8d(0.5) * (dVdseff_dVg - v8d(3.0) * Vdseff / p12));
                dPigcd_d = v8d(0.5) * p14 * dVdseff_dVd;
                dPigcd_b = v8d(0.5) * p14 * dVdseff_dVb;
            }
            v8d T7 = -Pigcd * Vdseff;
            v8d dT7_g0 = -Vdseff * dPigcd_g - Pigcd * dVdseff_dVg;
            v8d dT7_d  = -Vdseff * dPigcd_d - Pigcd * dVdseff_dVd + dT7_g0 * dVgsteff_dVd;
            v8d dT7_b  = (-Vdseff * dPigcd_b - Pigcd * dVdseff_dVb + dT7_g0 * dVgsteff_dVb) * dVbseff_dVb;
            v8d dT7_g  = dT7_g0 * dVgsteff_dVg;
            v8d T8     = T7 * T7 + v8d(2.0e-4);
            v8d dT8_g  = v8d(2.0) * T7 * dT7_g;
            v8d dT8_d  = v8d(2.0) * T7 * dT7_d;
            v8d dT8_b  = v8d(2.0) * T7 * dT7_b;

            __mmask8 m7hi = (T7 > v8d(EXP_THRESHOLD));
            __mmask8 m7lo = (T7 < v8d(-EXP_THRESHOLD));
            v8d T9_m  = v8_exp_m(~(m7hi | m7lo), T7, v8d(1.0));
            v8d T9    = v8_sel(m7hi, v8d(MAX_EXP), v8_sel(m7lo, v8d(MIN_EXP), T9_m));
            v8d dT9_g = v8_sel(m7hi | m7lo, v8d(0.0), T9_m * dT7_g);
            v8d dT9_d = v8_sel(m7hi | m7lo, v8d(0.0), T9_m * dT7_d);
            v8d dT9_b = v8_sel(m7hi | m7lo, v8d(0.0), T9_m * dT7_b);

            v8d T10s  = (T9 - v8d(1.0) + v8d(1.0e-4) - T7) / T8;
            v8d dT10s_g = (dT9_g - dT7_g - T10s * dT8_g) / T8;
            v8d dT10s_d = (dT9_d - dT7_d - T10s * dT8_d) / T8;
            v8d dT10s_b = (dT9_b - dT7_b - T10s * dT8_b) / T8;
            Igcs   = Igc * T10s;
            gIgcsg = dIgc_g * T10s + Igc * dT10s_g;
            gIgcsd = dIgc_d * T10s + Igc * dT10s_d;
            gIgcsb = (dIgc_b * T10s + Igc * dT10s_b) * dVbseff_dVb;

            v8d T10d  = (T7 * T9 - (T9 - v8d(1.0) - v8d(1.0e-4))) / T8;
            v8d dT10d_g = (dT7_g * T9 + (T7 - v8d(1.0)) * dT9_g - T10d * dT8_g) / T8;
            v8d dT10d_d = (dT7_d * T9 + (T7 - v8d(1.0)) * dT9_d - T10d * dT8_d) / T8;
            v8d dT10d_b = (dT7_b * T9 + (T7 - v8d(1.0)) * dT9_b - T10d * dT8_b) / T8;
            Igcd   = Igc * T10d;
            gIgcdg = dIgc_g * T10d + Igc * dT10d_g;
            gIgcdd = dIgc_d * T10d + Igc * dT10d_d;
            gIgcdb = (dIgc_b * T10d + Igc * dT10d_b) * dVbseff_dVb;

            /* Igs & Igd */
            v8d vf_sd = v8d::load(c->vfbsd) + v8d::load(c->vfbsdoff);
            v8d Ae = v8d::load(c->AechvbEdge), Be = v8d::load(c->BechvbEdge);
            v8d aigsd = v8d::load(c->aigsd), bigsd = v8d::load(c->bigsd), cigsd = v8d::load(c->cigsd);
            v8d T3e = aigsd * cigsd - bigsd;
            v8d T4e = bigsd * cigsd;
            auto do_igsd = [&](v8d vx, v8d &Iout, v8d &dg, v8d &dother) {
                v8d x0 = vx - vf_sd;
                v8d ve = v8_sqrt(x0 * x0 + v8d(1.0e-4));
                v8d dve = x0 / ve;
                v8d t2 = vx * ve;
                v8d dt2 = vx * dve + ve;
                v8d t5 = Be * (aigsd + T3e * ve - T4e * ve * ve);
                __mmask8 mh = (t5 > v8d(EXP_THRESHOLD)), ml = (t5 < v8d(-EXP_THRESHOLD));
                v8d t6m = v8_exp_m(~(mh | ml), t5, v8d(1.0));
                v8d t6  = v8_sel(mh, v8d(MAX_EXP), v8_sel(ml, v8d(MIN_EXP), t6m));
                v8d dt6 = v8_sel(mh | ml, v8d(0.0), t6m * Be * (T3e - v8d(2.0) * T4e * ve) * dve);
                Iout   = Ae * t2 * t6;
                dg     = Ae * (t2 * dt6 + t6 * dt2);
                dother = -dg;
            };
            do_igsd(vgs, Igs, gIgsg, gIgss);
            do_igsd(vgd, Igd, gIgdg, gIgdd);
        }

        if (igbMod) {
            v8d T0a = Vtm * v8d::load(c->nigbacc);
            v8d T1a = -Vgs_eff + Vbseff + Vfb;
            v8d Vxa = T1a / T0a;
            __mmask8 mha = (Vxa > v8d(EXP_THRESHOLD)), mla = (Vxa < v8d(-EXP_THRESHOLD));
            __mmask8 mva = ~(mha | mla);
            v8d eVa = v8_exp_m(mva, Vxa, v8d(1.0));
            v8d Vauxa = v8_sel(mha, T1a, v8_sel(mla, T0a * v8d(std::log(1.0 + MIN_EXP)), T0a * v8_log_m(mva, v8d(1.0) + eVa, v8d(0.0))));
            v8d dVauxa_b = v8_sel(mha, v8d(1.0), v8_sel(mla, v8d(0.0), eVa / (v8d(1.0) + eVa)));
            v8d dVauxa_g = v8_sel(mha, -dVgs_eff_dVg, v8_sel(mla, v8d(0.0), -dVauxa_b * dVgs_eff_dVg));

            v8d T2a = (Vgs_eff - Vbseff) * Vauxa;
            v8d dT2a_g = dVgs_eff_dVg * Vauxa + (Vgs_eff - Vbseff) * dVauxa_g;
            v8d dT2a_b = -Vauxa + (Vgs_eff - Vbseff) * dVauxa_b;

            v8d T11a = v8d(4.97232e-7) * weff_p * Leff * v8d::load(c->ToxRatio);
            v8d T12a = v8d(-7.45669e11) * toxe;
            v8d aa = v8d::load(c->aigbacc), ba = v8d::load(c->bigbacc), ca = v8d::load(c->cigbacc);
            v8d T3a = aa * ca - ba, T4a = ba * ca;
            v8d T5a = T12a * (aa + T3a * Voxacc - T4a * Voxacc * Voxacc);
            __mmask8 m5ha = (T5a > v8d(EXP_THRESHOLD)), m5la = (T5a < v8d(-EXP_THRESHOLD));
            v8d T6am = v8_exp_m(~(m5ha | m5la), T5a, v8d(1.0));
            v8d dT6af = T6am * T12a * (T3a - v8d(2.0) * T4a * Voxacc);
            v8d T6a = v8_sel(m5ha, v8d(MAX_EXP), v8_sel(m5la, v8d(MIN_EXP), T6am));
            v8d dT6a_g = v8_sel(m5ha | m5la, v8d(0.0), dT6af * dVoxacc_g);
            v8d dT6a_b = v8_sel(m5ha | m5la, v8d(0.0), dT6af * dVoxacc_b);
            v8d Igbacc   = T11a * T2a * T6a;
            v8d dIgbacc_g = T11a * (T2a * dT6a_g + T6a * dT2a_g);
            v8d dIgbacc_b = T11a * (T2a * dT6a_b + T6a * dT2a_b);

            v8d T0i = Vtm * v8d::load(c->nigbinv);
            v8d T1i = Voxdepinv - v8d::load(c->eigbinv);
            v8d Vxi = T1i / T0i;
            __mmask8 mhi = (Vxi > v8d(EXP_THRESHOLD)), mli = (Vxi < v8d(-EXP_THRESHOLD));
            __mmask8 mvi = ~(mhi | mli);
            v8d eVi = v8_exp_m(mvi, Vxi, v8d(1.0));
            v8d Vauxi = v8_sel(mhi, T1i, v8_sel(mli, T0i * v8d(std::log(1.0 + MIN_EXP)), T0i * v8_log_m(mvi, v8d(1.0) + eVi, v8d(0.0))));
            v8d sigi  = eVi / (v8d(1.0) + eVi);
            v8d dVauxi_g = v8_sel(mhi, dVd_g, v8_sel(mli, v8d(0.0), sigi * dVd_g));
            v8d dVauxi_d = v8_sel(mhi, dVd_d, v8_sel(mli, v8d(0.0), sigi * dVd_d));
            v8d dVauxi_b = v8_sel(mhi, dVd_b, v8_sel(mli, v8d(0.0), sigi * dVd_b));

            v8d T2i = (Vgs_eff - Vbseff) * Vauxi;
            v8d dT2i_g = dVgs_eff_dVg * Vauxi + (Vgs_eff - Vbseff) * dVauxi_g;
            v8d dT2i_d = (Vgs_eff - Vbseff) * dVauxi_d;
            v8d dT2i_b = -Vauxi + (Vgs_eff - Vbseff) * dVauxi_b;

            v8d T11i = T11a * v8d(0.75610);
            v8d T12i = T12a * v8d(1.31724);
            v8d ai = v8d::load(c->aigbinv), bi = v8d::load(c->bigbinv), ci = v8d::load(c->cigbinv);
            v8d T3i = ai * ci - bi, T4i = bi * ci;
            v8d T5i = T12i * (ai + T3i * Voxdepinv - T4i * Voxdepinv * Voxdepinv);
            __mmask8 m5hi = (T5i > v8d(EXP_THRESHOLD)), m5li = (T5i < v8d(-EXP_THRESHOLD));
            v8d T6im = v8_exp_m(~(m5hi | m5li), T5i, v8d(1.0));
            v8d dT6if = T6im * T12i * (T3i - v8d(2.0) * T4i * Voxdepinv);
            v8d T6i = v8_sel(m5hi, v8d(MAX_EXP), v8_sel(m5li, v8d(MIN_EXP), T6im));
            v8d dT6i_g = v8_sel(m5hi | m5li, v8d(0.0), dT6if * dVd_g);
            v8d dT6i_d = v8_sel(m5hi | m5li, v8d(0.0), dT6if * dVd_d);
            v8d dT6i_b = v8_sel(m5hi | m5li, v8d(0.0), dT6if * dVd_b);
            v8d Igbinv   = T11i * T2i * T6i;
            v8d dIgbinv_g = T11i * (T2i * dT6i_g + T6i * dT2i_g);
            v8d dIgbinv_d = T11i * (T2i * dT6i_d + T6i * dT2i_d);
            v8d dIgbinv_b = T11i * (T2i * dT6i_b + T6i * dT2i_b);

            Igb   = Igbinv + Igbacc;
            gIgbg = dIgbinv_g + dIgbacc_g;
            gIgbd = dIgbinv_d;
            gIgbb = (dIgbinv_b + dIgbacc_b) * dVbseff_dVb;
        }
    }

    /* 24. nf scaling */
    v8d nf = v8d::load(c->nf);
    cdrain *= nf; Gds *= nf; Gm *= nf; Gmb *= nf;
    Gbb *= nf; Gbg *= nf; Gbd *= nf; Isub *= nf;
    if (c->has_gidl) {
        Igidl *= nf; Ggidld *= nf; Ggidlg *= nf; Ggidlb *= nf;
        Igisl *= nf; Ggisls *= nf; Ggislg *= nf; Ggislb *= nf;
    }
    if (igcMod) {
        Igcs *= nf; gIgcsg *= nf; gIgcsd *= nf; gIgcsb *= nf;
        Igcd *= nf; gIgcdg *= nf; gIgcdd *= nf; gIgcdb *= nf;
        Igs *= nf;  gIgsg *= nf;  gIgss *= nf;
        Igd *= nf;  gIgdg *= nf;  gIgdd *= nf;
    }
    if (igbMod) {
        Igb *= nf; gIgbg *= nf; gIgbd *= nf; gIgbb *= nf;
    }
    v8d ggidls = -(Ggidld + Ggidlg + Ggidlb);
    v8d ggisld = -(Ggisls + Ggislg + Ggislb);
    v8d gIgbs  = -(gIgbg + gIgbd + gIgbb);
    v8d gIgcss = -(gIgcsg + gIgcsd + gIgcsb);
    v8d gIgcds = -(gIgcdg + gIgcdd + gIgcdb);

    /* 25. Intrinsic C-V (capMod == 2, CTM) */
    v8d qgate, qbulk, qdrn, cggb, cgdb, cgsb, cdgb, cddb, cdsb, cbgb, cbdb, cbsb;
    {
        __mmask8 m_vn = (Vbseff < v8d(0.0));
        v8d VbseffCV = v8_sel(m_vn, Vbseff, phi - Phis);
        v8d dVbseffCV_b(1.0); /* -dPhis_dVb == +1.0 */
        v8d CoxWL = v8d::load(c->CoxWL);

        v8d noff_p = v8d::load(c->noff);
        v8d noff = n * noff_p;
        v8d dnoff_d = noff_p * dn_dVd;
        v8d dnoff_b = noff_p * dn_dVb;
        v8d T0 = Vtm * noff;
        v8d voffcv = v8d::load(c->voffcv);
        v8d VgstNVt = (Vgst - voffcv) / T0;
        __mmask8 m_hi = (VgstNVt > v8d(EXP_THRESHOLD));
        __mmask8 m_lo = (VgstNVt < v8d(-EXP_THRESHOLD));
        __mmask8 m_vg = ~(m_hi | m_lo);
        v8d ExpV = v8_exp_m(m_vg, VgstNVt, v8d(1.0));
        v8d Vgc_m = T0 * v8_log_m(m_vg, v8d(1.0) + ExpV, v8d(0.0));
        v8d dVgc_g_m = ExpV / (v8d(1.0) + ExpV);
        v8d dVgc_d_m = -dVgc_g_m * (dVth_dVd + (Vgst - voffcv) / noff * dnoff_d) + Vgc_m / noff * dnoff_d;
        v8d dVgc_b_m = -dVgc_g_m * (dVth_dVb + (Vgst - voffcv) / noff * dnoff_b) + Vgc_m / noff * dnoff_b;
        dVgc_g_m *= dVgs_eff_dVg;

        v8d Vgc_lo = T0 * v8d(std::log(1.0 + MIN_EXP));
        v8d Vgc    = v8_sel(m_hi, Vgst - voffcv, v8_sel(m_lo, Vgc_lo, Vgc_m));
        v8d dVgc_g = v8_sel(m_hi, dVgs_eff_dVg, v8_sel(m_lo, v8d(0.0), dVgc_g_m));
        v8d dVgc_d = v8_sel(m_hi, -dVth_dVd, v8_sel(m_lo, Vgc_lo / noff * dnoff_d, dVgc_d_m));
        v8d dVgc_b = v8_sel(m_hi, -dVth_dVb, v8_sel(m_lo, Vgc_lo / noff * dnoff_b, dVgc_b_m));

        v8d vfbzb = v8d::load(c->vfbzb);
        v8d V3 = vfbzb - Vgs_eff + VbseffCV - v8d(DELTA_3);
        __mmask8 m_fb = (vfbzb <= v8d(0.0));
        v8d T0f = v8_sqrt(V3 * V3 + v8_sel(m_fb, v8d(-4.0 * DELTA_3) * vfbzb, v8d(4.0 * DELTA_3) * vfbzb));
        v8d T1f = v8d(0.5) * (v8d(1.0) + V3 / T0f);
        v8d Vfbeff = vfbzb - v8d(0.5) * (V3 + T0f);
        v8d dVfbeff_g = T1f * dVgs_eff_dVg;
        v8d dVfbeff_b = -T1f * dVbseffCV_b;

        v8d Cox = coxp;
        v8d Tox = v8d(1.0e8) * toxp;
        v8d T0c = (Vgs_eff - VbseffCV - vfbzb) / Tox;
        v8d dT0c_g = dVgs_eff_dVg / Tox;
        v8d dT0c_b = -dVbseffCV_b / Tox;
        v8d acde = v8d::load(c->acde);
        v8d ldeb = v8d::load(c->ldeb);
        v8d tmp = T0c * acde;
        __mmask8 m_in = (tmp > v8d(-EXP_THRESHOLD)) & (tmp < v8d(EXP_THRESHOLD));
        v8d Tcen_m = ldeb * v8_exp_m(m_in, tmp, v8d(1.0));
        v8d Tcen = v8_sel(m_in, Tcen_m, v8_sel(tmp <= v8d(-EXP_THRESHOLD), ldeb * v8d(MIN_EXP), ldeb * v8d(MAX_EXP)));
        v8d dTcen_g = v8_sel(m_in, acde * Tcen_m * dT0c_g, v8d(0.0));
        v8d dTcen_b = v8_sel(m_in, acde * Tcen_m * dT0c_b, v8d(0.0));

        v8d LINK = v8d(1.0e-3) * toxp;
        v8d V3l = ldeb - Tcen - LINK;
        v8d V4l = v8_sqrt(V3l * V3l + v8d(4.0) * LINK * ldeb);
        Tcen = ldeb - v8d(0.5) * (V3l + V4l);
        v8d T1l = v8d(0.5) * (v8d(1.0) + V3l / V4l);
        dTcen_g *= T1l; dTcen_b *= T1l;

        v8d Ccen = v8d(EPSSI) / Tcen;
        v8d T2c = Cox / (Cox + Ccen);
        v8d Coxeff = T2c * Ccen;
        v8d T3c = -Ccen / Tcen;
        v8d dCox_fac = T2c * T2c * T3c;
        v8d dCox_g = dCox_fac * dTcen_g;
        v8d dCox_b = dCox_fac * dTcen_b;
        v8d CoxWLcen = CoxWL * Coxeff / coxe;

        v8d Qac0 = CoxWLcen * (Vfbeff - vfbzb);
        v8d QovCox = Qac0 / Coxeff;
        v8d dQac0_g = CoxWLcen * dVfbeff_g + QovCox * dCox_g;
        v8d dQac0_b = CoxWLcen * dVfbeff_b + QovCox * dCox_b;

        v8d T0s = v8d(0.5) * k1ox;
        v8d T3s = Vgs_eff - Vfbeff - VbseffCV - Vgc;
        __mmask8 mk0 = (k1ox == v8d(0.0));
        __mmask8 mt3 = (T3s < v8d(0.0));
        v8d T1s_p = v8_sqrt(T0s * T0s + v8_sel(mt3, v8d(0.0), T3s));
        v8d T1s = v8_sel(mk0, v8d(0.0), v8_sel(mt3, T0s + T3s / v8_sel(mk0, v8d(1.0), k1ox), T1s_p));
        v8d T2s = v8_sel(mk0, v8d(0.0), v8_sel(mt3, CoxWLcen, CoxWLcen * T0s / T1s_p));
        v8d Qsub0 = CoxWLcen * k1ox * (T1s - T0s);
        QovCox = Qsub0 / Coxeff;
        v8d dQsub0_g = T2s * (dVgs_eff_dVg - dVfbeff_g - dVgc_g) + QovCox * dCox_g;
        v8d dQsub0_d = -T2s * dVgc_d;
        v8d dQsub0_b = -T2s * (dVfbeff_b + dVbseffCV_b + dVgc_b) + QovCox * dCox_b;

        /* Gate-bias dependent delta Phis */
        v8d moin = v8d::load(c->moin);
        __mmask8 mkle = (k1ox <= v8d(0.0));
        v8d Den = v8_sel(mkle, v8d(0.25) * moin * Vtm, moin * Vtm * k1ox * k1ox);
        v8d T0dp = v8_sel(mkle, v8d(0.5) * sqrtPhi, k1ox * sqrtPhi);
        v8d T1dp = v8d(2.0) * T0dp + Vgc;
        v8d DeltaPhi = Vtm * v8_log_safe(v8d(1.0) + T1dp * Vgc / Den);
        v8d dDeltaPhi_g = v8d(2.0) * Vtm * (T1dp - T0dp) / (Den + T1dp * Vgc);

        v8d T0v = Vgc - DeltaPhi - v8d(0.001);
        v8d dT0v_g = v8d(1.0) - dDeltaPhi_g;
        v8d T1v = v8_sqrt(T0v * T0v + Vgc * v8d(0.004));
        v8d VgDP = v8d(0.5) * (T0v + T1v);
        v8d dVgDP_g = v8d(0.5) * (dT0v_g + (T0v * dT0v_g + v8d(0.002)) / T1v);

        v8d Tox2 = Tox + Tox;
        v8d T0t = (Vgc + v8d::load(c->vtfbphi2)) / Tox2;
        v8d tmpt = v8_exp_safe(v8d(0.7) * v8_log_safe(T0t));
        v8d T1t = v8d(1.0) + tmpt;
        v8d T2t = v8d(0.7) * tmpt / (T0t * Tox2);
        v8d Tcen2 = v8d(1.9e-9) / T1t;
        v8d dTcen2_0 = -Tcen2 * T2t / T1t;
        v8d dTcen2_d = dTcen2_0 * dVgc_d;
        v8d dTcen2_b = dTcen2_0 * dVgc_b;
        v8d dTcen2_g = dTcen2_0 * dVgc_g;

        v8d Ccen2 = v8d(EPSSI) / Tcen2;
        v8d T0e = Cox / (Cox + Ccen2);
        v8d Coxeff2 = T0e * Ccen2;
        v8d dCox2_f = T0e * T0e * (-Ccen2 / Tcen2);
        v8d dCox2_d = dCox2_f * dTcen2_d;
        v8d dCox2_b = dCox2_f * dTcen2_b;
        v8d dCox2_g = dCox2_f * dTcen2_g;
        v8d CoxWLcen2 = CoxWL * Coxeff2 / coxe;

        v8d abf = v8d::load(c->abulkCVfactor);
        v8d AbulkCV = Abulk0 * abf;
        v8d dAbulkCV_b = abf * dAbulk0_dVb;
        v8d VdsatCV = VgDP / AbulkCV;

        v8d T0cv = VdsatCV - Vds - v8d(DELTA_4);
        v8d dT0cv_g = dVgDP_g / AbulkCV;
        v8d dT0cv_b = -VdsatCV * dAbulkCV_b / AbulkCV;
        v8d T1cv = v8_sqrt(T0cv * T0cv + v8d(4.0 * DELTA_4) * VdsatCV);
        v8d dT1cv_0 = (T0cv + v8d(2.0 * DELTA_4)) / T1cv;
        v8d dT1cv_d = -T0cv / T1cv;
        v8d dT1cv_b = dT1cv_0 * dT0cv_b;
        v8d dT1cv_g = dT1cv_0 * dT0cv_g;
        __mmask8 m_ge = (T0cv >= v8d(0.0));
        v8d inv_d = v8d(1.0) / v8_sel(m_ge, v8d(1.0), T1cv - T0cv);
        v8d T3cv = v8d(2.0 * DELTA_4) * inv_d;
        v8d T4cv = v8d(1.0) - T3cv;
        v8d T5cv = VdsatCV * T3cv * inv_d;
        v8d VdseffCV    = v8_sel(m_ge, VdsatCV - v8d(0.5) * (T0cv + T1cv), VdsatCV * T4cv);
        v8d dVdseffCV_g = v8_sel(m_ge, v8d(0.5) * (dT0cv_g - dT1cv_g), dT0cv_g * T4cv + T5cv * (dT1cv_g - dT0cv_g));
        v8d dVdseffCV_d = v8_sel(m_ge, v8d(0.5) * (v8d(1.0) - dT1cv_d), T5cv * (dT1cv_d + v8d(1.0)));
        v8d dVdseffCV_b = v8_sel(m_ge, v8d(0.5) * (dT0cv_b - dT1cv_b), dT0cv_b * (v8d(1.0) - T5cv) + T5cv * dT1cv_b);
        __mmask8 m_zv = (Vds == v8d(0.0));
        VdseffCV    = v8_sel(m_zv, v8d(0.0), VdseffCV);
        dVdseffCV_g = v8_sel(m_zv, v8d(0.0), dVdseffCV_g);
        dVdseffCV_b = v8_sel(m_zv, v8d(0.0), dVdseffCV_b);

        v8d A0 = AbulkCV * VdseffCV;
        v8d A1 = VgDP;
        v8d A2 = v8d(12.0) * (A1 - v8d(0.5) * A0 + v8d(1.0e-20));
        v8d A3 = A0 / A2;
        v8d A4 = v8d(1.0) - v8d(12.0) * A3 * A3;
        v8d A5 = AbulkCV * (v8d(6.0) * A0 * (v8d(4.0) * A1 - A0) / (A2 * A2) - v8d(0.5));
        v8d A6 = A5 * VdseffCV / AbulkCV;

        v8d qg1 = CoxWLcen2 * (A1 - A0 * (v8d(0.5) - A3));
        QovCox = qg1 / Coxeff2;
        v8d Cgg1_0 = CoxWLcen2 * (A4 * dVgDP_g + A5 * dVdseffCV_g);
        v8d Cgd1 = CoxWLcen2 * A5 * dVdseffCV_d + Cgg1_0 * dVgc_d + QovCox * dCox2_d;
        v8d Cgb1 = CoxWLcen2 * (A5 * dVdseffCV_b + A6 * dAbulkCV_b) + Cgg1_0 * dVgc_b + QovCox * dCox2_b;
        v8d Cgg1 = Cgg1_0 * dVgc_g + QovCox * dCox2_g;

        v8d A7 = v8d(1.0) - AbulkCV;
        v8d A8 = A2 * A2;
        v8d A9 = v8d(12.0) * A7 * A0 * A0 / (A8 * AbulkCV);
        v8d A10 = A9 * dVgDP_g;
        v8d A11 = -A7 * A5 / AbulkCV;
        v8d A12 = -(A9 * A1 / AbulkCV + VdseffCV * (v8d(0.5) - A0 / A2));

        v8d qb1 = CoxWLcen2 * A7 * (v8d(0.5) * VdseffCV - A0 * VdseffCV / A2);
        QovCox = qb1 / Coxeff2;
        v8d Cbg1_0 = CoxWLcen2 * (A10 + A11 * dVdseffCV_g);
        v8d Cbd1 = CoxWLcen2 * A11 * dVdseffCV_d + Cbg1_0 * dVgc_d + QovCox * dCox2_d;
        v8d Cbb1 = CoxWLcen2 * (A11 * dVdseffCV_b + A12 * dAbulkCV_b) + Cbg1_0 * dVgc_b + QovCox * dCox2_b;
        v8d Cbg1 = Cbg1_0 * dVgc_g + QovCox * dCox2_g;

        v8d qsrc, Csg, Csd, Csb;
        if (c->xpart_mode == 2) {
            /* 0/100 partition */
            qsrc = -CoxWLcen2 * (A1 * v8d(0.5) + A0 * v8d(0.25) - v8d(0.5) * A0 * A0 / A2);
            QovCox = qsrc / Coxeff2;
            v8d B2 = A2 + A2;
            v8d B3 = B2 * B2;
            v8d B7 = -(v8d(0.25) - v8d(12.0) * A0 * (v8d(4.0) * A1 - A0) / B3);
            v8d B4 = -(v8d(0.5) + v8d(24.0) * A0 * A0 / B3) * dVgDP_g;
            v8d B5 = B7 * AbulkCV;
            v8d B6 = B7 * VdseffCV;
            v8d Csg0 = CoxWLcen2 * (B4 + B5 * dVdseffCV_g);
            Csd = CoxWLcen2 * B5 * dVdseffCV_d + Csg0 * dVgc_d + QovCox * dCox2_d;
            Csb = CoxWLcen2 * (B5 * dVdseffCV_b + B6 * dAbulkCV_b) + Csg0 * dVgc_b + QovCox * dCox2_b;
            Csg = Csg0 * dVgc_g + QovCox * dCox2_g;
        } else if (c->xpart_mode == 0) {
            /* 40/60 partition */
            v8d B2 = A2 / v8d(12.0);
            v8d B3 = v8d(0.5) * CoxWLcen2 / (B2 * B2);
            v8d B4 = A1 * (v8d(2.0 / 3.0) * A0 * A0 + A1 * (A1 - v8d(4.0 / 3.0) * A0)) - v8d(2.0 / 15.0) * A0 * A0 * A0;
            qsrc = -B3 * B4;
            QovCox = qsrc / Coxeff2;
            v8d B8 = v8d(4.0 / 3.0) * A1 * (A1 - A0) + v8d(0.4) * A0 * A0;
            v8d B5 = v8d(-2.0) * qsrc / B2 - B3 * (A1 * (v8d(3.0) * A1 - v8d(8.0 / 3.0) * A0) + v8d(2.0 / 3.0) * A0 * A0);
            v8d B6 = AbulkCV * (qsrc / B2 + B3 * B8);
            v8d B7 = B6 * VdseffCV / AbulkCV;
            v8d Csg0 = B5 * dVgDP_g + B6 * dVdseffCV_g;
            Csd = Csg0 * dVgc_d + B6 * dVdseffCV_d + QovCox * dCox2_d;
            Csb = Csg0 * dVgc_b + B6 * dVdseffCV_b + B7 * dAbulkCV_b + QovCox * dCox2_b;
            Csg = Csg0 * dVgc_g + QovCox * dCox2_g;
        } else {
            /* 50/50 partition */
            qsrc = v8d(-0.5) * qg1;
            Csg  = v8d(-0.5) * Cgg1;
            Csd  = v8d(-0.5) * Cgd1;
            Csb  = v8d(-0.5) * Cgb1;
        }

        qgate = qg1 + Qac0 + Qsub0 - qb1;
        qbulk = qb1 - (Qac0 + Qsub0);
        qdrn  = -(qgate + qbulk + qsrc);

        v8d Cbg = Cbg1 - dQac0_g - dQsub0_g;
        v8d Cbd = Cbd1 - dQsub0_d;
        v8d Cbb = Cbb1 - dQac0_b - dQsub0_b;
        v8d Cgg = Cgg1 - Cbg;
        v8d Cgd = Cgd1 - Cbd;
        v8d Cgb = (Cgb1 - Cbb) * dVbseff_dVb;
        Cbb *= dVbseff_dVb;
        Csb *= dVbseff_dVb;

        cggb = Cgg;
        cgdb = Cgd;
        cgsb = -(Cgg + Cgd + Cgb);
        cdgb = -(Cgg + Cbg + Csg);
        cddb = -(Cgd + Cbd + Csd);
        cdsb = Cgg + Cgd + Cgb + Cbg + Cbd + Cbb + Csg + Csd + Csb;
        cbgb = Cbg;
        cbdb = Cbd;
        cbsb = -(Cbg + Cbd + Cbb);
    }

    /* 26. Junction C-V (qbs, capbs, qbd, capbd) */
    auto eval_jct_cv = [](v8d vj, v8d cz, v8d czsw, v8d czswg,
                          v8d mj, v8d mjsw, v8d mjswg,
                          v8d pb, v8d pbsw, v8d pbswg,
                          v8d &qj_out, v8d &cj_out) {
        __mmask8 m_z  = (vj == v8d(0.0));
        __mmask8 m_lt = (vj < v8d(0.0));
        v8d qn(0.0), cn(0.0);
        auto add_comp = [&](v8d czc, v8d mjc, v8d pbc) {
            __mmask8 mc = m_lt & (czc > v8d(0.0));
            if (!mc) return;
            v8d arg = v8_sel(mc, v8d(1.0) - vj / pbc, v8d(1.0));
            __mmask8 mh = mc & (mjc == v8d(0.5));
            __mmask8 mp = mc & ~mh;
            v8d sarg_h = mh ? (v8d(1.0) / v8_sqrt(arg)) : v8d(1.0);
            v8d sarg_p = mp ? v8_exp_m(mp, -mjc * v8_log_m(mp, arg, v8d(0.0)), v8d(1.0)) : v8d(1.0);
            v8d sarg = v8_sel(mh, sarg_h, sarg_p);
            qn += v8_sel(mc, pbc * czc * (v8d(1.0) - arg * sarg) / (v8d(1.0) - mjc), v8d(0.0));
            cn += v8_sel(mc, czc * sarg, v8d(0.0));
        };
        add_comp(cz,    mj,    pb);
        add_comp(czsw,  mjsw,  pbsw);
        add_comp(czswg, mjswg, pbswg);

        v8d T0 = cz + czsw + czswg;
        v8d T1 = vj * (cz * mj / pb + czsw * mjsw / pbsw + czswg * mjswg / pbswg);
        qj_out = v8_sel(m_z, v8d(0.0), v8_sel(m_lt, qn, vj * (T0 + v8d(0.5) * T1)));
        cj_out = v8_sel(m_z, T0,       v8_sel(m_lt, cn, T0 + T1));
    };
    v8d qbs, capbs, qbd, capbd;
    eval_jct_cv(vbs_jct, v8d::load(c->czbs), v8d::load(c->czbssw), v8d::load(c->czbsswg),
                v8d::load(c->MJS), v8d::load(c->MJSWS), v8d::load(c->MJSWGS),
                v8d::load(c->PhiBS), v8d::load(c->PhiBSWS), v8d::load(c->PhiBSWGS), qbs, capbs);
    eval_jct_cv(vbd_jct, v8d::load(c->czbd), v8d::load(c->czbdsw), v8d::load(c->czbdswg),
                v8d::load(c->MJD), v8d::load(c->MJSWD), v8d::load(c->MJSWGD),
                v8d::load(c->PhiBD), v8d::load(c->PhiBSWD), v8d::load(c->PhiBSWGD), qbd, capbd);

    /* 27. Overlap C-V (capMod == 2, rgateMod == 0) */
    v8d cgdo, qgdo, cgso, qgso;
    {
        v8d T0 = vgd + v8d(DELTA_1);
        v8d T1 = v8_sqrt(T0 * T0 + v8d(4.0 * DELTA_1));
        v8d T2 = v8d(0.5) * (T0 - T1);
        v8d T3 = v8d::load(c->weffCV_cgdl);
        v8d kd = v8d::load(c->ckappad);
        v8d T4 = v8_sqrt(v8d(1.0) - v8d(4.0) * T2 / kd);
        v8d cgdo_p = v8d::load(c->cgdo_p);
        cgdo = (cgdo_p + T3 - T3 * (v8d(1.0) - v8d(1.0) / T4) * (v8d(0.5) - v8d(0.5) * T0 / T1)) * nf;
        qgdo = ((cgdo_p + T3) * vgd - T3 * (T2 + v8d(0.5) * kd * (T4 - v8d(1.0)))) * nf;

        T0 = vgs + v8d(DELTA_1);
        T1 = v8_sqrt(T0 * T0 + v8d(4.0 * DELTA_1));
        T2 = v8d(0.5) * (T0 - T1);
        T3 = v8d::load(c->weffCV_cgsl);
        v8d ks = v8d::load(c->ckappas);
        T4 = v8_sqrt(v8d(1.0) - v8d(4.0) * T2 / ks);
        v8d cgso_p = v8d::load(c->cgso_p);
        cgso = (cgso_p + T3 - T3 * (v8d(1.0) - v8d(1.0) / T4) * (v8d(0.5) - v8d(0.5) * T0 / T1)) * nf;
        qgso = ((cgso_p + T3) * vgs - T3 * (T2 + v8d(0.5) * ks * (T4 - v8d(1.0)))) * nf;
    }

    /* 28. Total capacitances & charges (line755..4340, rgateMod == 0, trnqsMod == 0) */
    v8d ag0(ag0_s);
    v8d cgbo = v8d::load(c->cgbo_p);
    v8d qgb  = cgbo * vgb;
    v8d qgate_tot = qgate + qgdo + qgso + qgb;
    v8d qbulk_tot = qbulk - qgb;
    v8d qdrn_fwd  = qdrn - qgdo;
    v8d qsrc_fwd  = -(qgate_tot + qbulk_tot + qdrn_fwd);
    v8d qsrc_rev  = qdrn - qgso;
    v8d qdrn_rev  = -(qgate_tot + qbulk_tot + qsrc_rev);
    v8d qdrn_tot  = v8_sel(m_fwd, qdrn_fwd, qdrn_rev);
    v8d qsrc_tot  = v8_sel(m_fwd, qsrc_fwd, qsrc_rev);

    v8d qg_st = qgate_tot;
    v8d qd_st = qdrn_tot - qbd;
    v8d qs_st = qsrc_tot - qbs;
    v8d qb_st = rbodyMod ? qbulk_tot : (qbulk_tot + qbd + qbs);

    v8d gcggb = (cggb + cgdo + cgso + cgbo) * ag0;
    v8d gcgdb = (v8_sel(m_fwd, cgdb, cgsb) - cgdo) * ag0;
    v8d gcgsb = (v8_sel(m_fwd, cgsb, cgdb) - cgso) * ag0;
    v8d gcgbb = -(gcggb + gcgdb + gcgsb);

    v8d gcdgb_f = (cdgb - cgdo) * ag0;
    v8d gcsgb_f = -(cggb + cbgb + cdgb + cgso) * ag0;
    v8d gcdgb_r = -(cggb + cbgb + cdgb + cgdo) * ag0;
    v8d gcsgb_r = (cdgb - cgso) * ag0;
    v8d gcdgb = v8_sel(m_fwd, gcdgb_f, gcdgb_r);
    v8d gcsgb = v8_sel(m_fwd, gcsgb_f, gcsgb_r);
    v8d gcbgb = (cbgb - cgbo) * ag0;

    v8d gcddb = v8_sel(m_fwd, (cddb + capbd + cgdo) * ag0, (capbd + cgdo - (cgsb + cbsb + cdsb)) * ag0);
    v8d gcdsb = v8_sel(m_fwd, cdsb * ag0, -(cgdb + cbdb + cddb) * ag0);
    v8d gcsdb = v8_sel(m_fwd, -(cgdb + cbdb + cddb) * ag0, cdsb * ag0);
    v8d gcssb = v8_sel(m_fwd, (capbs + cgso - (cgsb + cbsb + cdsb)) * ag0, (cddb + capbs + cgso) * ag0);

    v8d gcdbb, gcsbb, gcbdb, gcbsb, gcdbdb, gcsbsb;
    if (!rbodyMod) {
        gcdbb  = -(gcdgb + gcddb + gcdsb);
        gcsbb  = -(gcsgb + gcsdb + gcssb);
        gcbdb  = (v8_sel(m_fwd, cbdb, cbsb) - capbd) * ag0;
        gcbsb  = (v8_sel(m_fwd, cbsb, cbdb) - capbs) * ag0;
        gcdbdb = v8d(0.0);
        gcsbsb = v8d(0.0);
    } else {
        gcdbb  = -(gcdgb + gcddb + gcdsb) + capbd * ag0;
        gcsbb  = -(gcsgb + gcsdb + gcssb) + capbs * ag0;
        gcbdb  = v8_sel(m_fwd, cbdb, cbsb) * ag0;
        gcbsb  = v8_sel(m_fwd, cbsb, cbdb) * ag0;
        gcdbdb = -capbd * ag0;
        gcsbsb = -capbs * ag0;
    }
    v8d gcbbb = -(gcbdb + gcbgb + gcbsb);

    /* 29. Store states & run NIintegrate + store instance fields for convTest */
    alignas(64) double a_von[8], a_vdsat[8], a_cd[8], a_gm[8], a_gds[8], a_gmb[8];
    alignas(64) double a_cbs[8], a_gbs[8], a_cbd[8], a_gbd[8];
    alignas(64) double a_csub[8], a_gbgs[8], a_gbds[8], a_gbbs[8];
    alignas(64) double a_qg[8], a_qd[8], a_qb[8], a_qs[8], a_qbs[8], a_qbd[8];
    alignas(64) double a_cqg[8], a_cqd[8], a_cqb[8], a_cqbs[8], a_cqbd[8];
    alignas(64) double a_gstot[8], a_gstotd[8], a_gstotg[8], a_gstots[8], a_gstotb[8];
    alignas(64) double a_gdtot[8], a_gdtotd[8], a_gdtotg[8], a_gdtots[8], a_gdtotb[8];
    alignas(64) double a_Igidl[8], a_ggidld[8], a_ggidlg[8], a_ggidlb[8], a_ggidls[8];
    alignas(64) double a_Igisl[8], a_ggisls[8], a_ggislg[8], a_ggislb[8], a_ggisld[8];
    alignas(64) double a_Igcs[8], a_gIgcsg[8], a_gIgcsd[8], a_gIgcss[8], a_gIgcsb[8];
    alignas(64) double a_Igcd[8], a_gIgcdg[8], a_gIgcdd[8], a_gIgcds[8], a_gIgcdb[8];
    alignas(64) double a_Igs[8], a_gIgsg[8], a_gIgss[8], a_Igd[8], a_gIgdg[8], a_gIgdd[8];
    alignas(64) double a_Igb[8], a_gIgbg[8], a_gIgbd[8], a_gIgbs[8], a_gIgbb[8];

    Vth.store(a_von); Vdsat.store(a_vdsat); cdrain.store(a_cd); Gm.store(a_gm); Gds.store(a_gds); Gmb.store(a_gmb);
    cbs.store(a_cbs); gbs.store(a_gbs); cbd.store(a_cbd); gbd.store(a_gbd);
    Isub.store(a_csub); Gbg.store(a_gbgs); Gbd.store(a_gbds); Gbb.store(a_gbbs);
    qg_st.store(a_qg); qd_st.store(a_qd); qb_st.store(a_qb); qs_st.store(a_qs);
    qbs.store(a_qbs); qbd.store(a_qbd);
    if (rdsMod) {
        gstot.store(a_gstot); gstotd.store(a_gstotd); gstotg.store(a_gstotg); gstots.store(a_gstots); gstotb.store(a_gstotb);
        gdtot.store(a_gdtot); gdtotd.store(a_gdtotd); gdtotg.store(a_gdtotg); gdtots.store(a_gdtots); gdtotb.store(a_gdtotb);
    }
    if (c->has_gidl) {
        Igidl.store(a_Igidl); Ggidld.store(a_ggidld); Ggidlg.store(a_ggidlg); Ggidlb.store(a_ggidlb); ggidls.store(a_ggidls);
        Igisl.store(a_Igisl); Ggisls.store(a_ggisls); Ggislg.store(a_ggislg); Ggislb.store(a_ggislb); ggisld.store(a_ggisld);
    }
    if (igcMod) {
        Igcs.store(a_Igcs); gIgcsg.store(a_gIgcsg); gIgcsd.store(a_gIgcsd); gIgcss.store(a_gIgcss); gIgcsb.store(a_gIgcsb);
        Igcd.store(a_Igcd); gIgcdg.store(a_gIgcdg); gIgcdd.store(a_gIgcdd); gIgcds.store(a_gIgcds); gIgcdb.store(a_gIgcdb);
        Igs.store(a_Igs); gIgsg.store(a_gIgsg); gIgss.store(a_gIgss);
        Igd.store(a_Igd); gIgdg.store(a_gIgdg); gIgdd.store(a_gIgdd);
    }
    if (igbMod) {
        Igb.store(a_Igb); gIgbg.store(a_gIgbg); gIgbd.store(a_gIgbd); gIgbs.store(a_gIgbs); gIgbb.store(a_gIgbb);
    }

    const int tn_on = ngspice_trannoise_enabled() && (ngspice_trannoise_devmask() & 2);
    alignas(64) double a_vgsteff[8], a_vdseff[8], a_abulk[8], a_abulk0[8], a_abovvgst[8], a_nstar[8];
    alignas(64) double a_ueff[8], a_esatl[8], a_idovvds[8], a_rds[8], a_coxeff[8], a_vds_iv[8];
    if (tn_on) {
        Vgsteff.store(a_vgsteff);
        Vdseff.store(a_vdseff);
        Abulk_pre_keta.store(a_abulk);
        Abulk0.store(a_abulk0);
        (Abulk / Vgst2Vtm).store(a_abovvgst);
        nstar_v.store(a_nstar);
        ueff.store(a_ueff);
        EsatL.store(a_esatl);
        Ids.store(a_idovvds);
        Rds.store(a_rds);
        Coxeff_iv.store(a_coxeff);
        Vds.store(a_vds_iv);
    }

    int noncon_local = 0;
    const int not_initfix = !(ckt->CKTmode & MODEINITFIX);
    const int ni_method = ckt->CKTintegrateMethod;
    const int ni_order  = ckt->CKTorder;
    const double ni_ag0 = ckt->CKTag[0];
    const double ni_ag1 = ckt->CKTag[1];
    const double ni_ag2 = ckt->CKTag[2];
    for (int l = 0; l < 8; ++l) {
        BSIM4v5instance *h = c->inst[l];
        h->BSIM4v5mode  = ((m_fwd >> l) & 1) ? 1 : -1;
        h->BSIM4v5von   = a_von[l];
        h->BSIM4v5vdsat = a_vdsat[l];
        h->BSIM4v5qgate = a_qg[l];
        h->BSIM4v5cd    = a_cd[l];
        h->BSIM4v5gm   = a_gm[l];
        h->BSIM4v5gds  = a_gds[l];
        h->BSIM4v5gmbs = a_gmb[l];
        h->BSIM4v5cbs  = a_cbs[l];
        h->BSIM4v5gbs  = a_gbs[l];
        h->BSIM4v5cbd  = a_cbd[l];
        h->BSIM4v5gbd  = a_gbd[l];
        h->BSIM4v5csub = a_csub[l];
        if (tn_on) {
            BSIM4v5model *tm = c->mod[l];
            struct bsim4v5SizeDependParam *tp = h->pParam;
            h->BSIM4v5Vgsteff      = a_vgsteff[l];
            h->BSIM4v5Vdseff       = a_vdseff[l];
            h->BSIM4v5Abulk        = a_abulk[l];
            h->BSIM4v5AbovVgst2Vtm = a_abovvgst[l];
            h->BSIM4v5nstar        = a_nstar[l];
            h->BSIM4v5ueff         = a_ueff[l];
            h->BSIM4v5EsatL        = a_esatl[l];
            h->BSIM4v5grdsw   = (a_rds[l] > 0.0) ? (1.0 / a_rds[l]) : 0.0;
            {
                double idov = a_idovvds[l];
                if (idov <= 1.0e-9) idov = 1.0e-9;
                h->BSIM4v5IdovVds = idov * h->BSIM4v5nf;
            }
            if (tm->BSIM4v5tnoiMod == 0) {
                double ab_cv = a_abulk0[l] * tp->BSIM4v5abulkCVfactor;
                double vdsat_cv = (ab_cv != 0.0) ? (a_vgsteff[l] / ab_cv) : 0.0;
                double t0_cv = vdsat_cv - a_vds_iv[l] - DELTA_4;
                double t1_cv = std::sqrt(t0_cv * t0_cv + 4.0 * DELTA_4 * vdsat_cv);
                double vdseff_cv;
                if (a_vds_iv[l] == 0.0) {
                    vdseff_cv = 0.0;
                } else if (t0_cv >= 0.0) {
                    vdseff_cv = vdsat_cv - 0.5 * (t0_cv + t1_cv);
                } else {
                    double t3_cv = (DELTA_4 + DELTA_4) / (t1_cv - t0_cv);
                    vdseff_cv = vdsat_cv * (1.0 - t3_cv);
                }
                double q_t0 = ab_cv * vdseff_cv;
                double q_t1 = 12.0 * (a_vgsteff[l] - 0.5 * q_t0 + 1.0e-20);
                double q_t2 = vdseff_cv / q_t1;
                double q_t3 = q_t0 * q_t2;
                h->BSIM4v5qinv = a_coxeff[l] * tp->BSIM4v5weffCV * h->BSIM4v5nf *
                                 tp->BSIM4v5leffCV * (a_vgsteff[l] - 0.5 * q_t0 + ab_cv * q_t3);
            }
        }
        h->BSIM4v5gbgs = a_gbgs[l];
        h->BSIM4v5gbds = a_gbds[l];
        h->BSIM4v5gbbs = a_gbbs[l];
        if (rdsMod) {
            h->BSIM4v5gstot  = a_gstot[l];  h->BSIM4v5gstotd = a_gstotd[l];
            h->BSIM4v5gstotg = a_gstotg[l]; h->BSIM4v5gstots = a_gstots[l]; h->BSIM4v5gstotb = a_gstotb[l];
            h->BSIM4v5gdtot  = a_gdtot[l];  h->BSIM4v5gdtotd = a_gdtotd[l];
            h->BSIM4v5gdtotg = a_gdtotg[l]; h->BSIM4v5gdtots = a_gdtots[l]; h->BSIM4v5gdtotb = a_gdtotb[l];
        }
        if (c->has_gidl) {
            h->BSIM4v5Igidl  = a_Igidl[l];  h->BSIM4v5ggidld = a_ggidld[l];
            h->BSIM4v5ggidlg = a_ggidlg[l]; h->BSIM4v5ggidlb = a_ggidlb[l]; h->BSIM4v5ggidls = a_ggidls[l];
            h->BSIM4v5Igisl  = a_Igisl[l];  h->BSIM4v5ggisls = a_ggisls[l];
            h->BSIM4v5ggislg = a_ggislg[l]; h->BSIM4v5ggislb = a_ggislb[l]; h->BSIM4v5ggisld = a_ggisld[l];
        }
        if (igcMod) {
            h->BSIM4v5Igcs = a_Igcs[l]; h->BSIM4v5gIgcsg = a_gIgcsg[l]; h->BSIM4v5gIgcsd = a_gIgcsd[l];
            h->BSIM4v5gIgcss = a_gIgcss[l]; h->BSIM4v5gIgcsb = a_gIgcsb[l];
            h->BSIM4v5Igcd = a_Igcd[l]; h->BSIM4v5gIgcdg = a_gIgcdg[l]; h->BSIM4v5gIgcdd = a_gIgcdd[l];
            h->BSIM4v5gIgcds = a_gIgcds[l]; h->BSIM4v5gIgcdb = a_gIgcdb[l];
            h->BSIM4v5Igs = a_Igs[l]; h->BSIM4v5gIgsg = a_gIgsg[l]; h->BSIM4v5gIgss = a_gIgss[l];
            h->BSIM4v5Igd = a_Igd[l]; h->BSIM4v5gIgdg = a_gIgdg[l]; h->BSIM4v5gIgdd = a_gIgdd[l];
        }
        if (igbMod) {
            h->BSIM4v5Igb = a_Igb[l]; h->BSIM4v5gIgbg = a_gIgbg[l]; h->BSIM4v5gIgbd = a_gIgbd[l];
            h->BSIM4v5gIgbs = a_gIgbs[l]; h->BSIM4v5gIgbb = a_gIgbb[l];
        }

        if ((c->off_flag[l] == 0 || not_initfix) && check_a[l] == 1) noncon_local++;

        s0[c->st_vds[l]] = vds_a[l];
        s0[c->st_vgs[l]] = vgs_a[l];
        s0[c->st_vbs[l]] = vbs_a[l];
        s0[c->st_vbd[l]] = vbd_a[l];
        if (rbodyMod) {
            s0[c->st_vdbs[l]] = vdbs_a[l];
            s0[c->st_vdbd[l]] = vdbd_a[l];
            s0[c->st_vsbs[l]] = vsbs_a[l];
        }
        if (rdsMod) {
            s0[c->st_vses[l]] = vses_a[l];
            s0[c->st_vdes[l]] = vdes_a[l];
        }
        s0[c->st_qbs[l]] = a_qbs[l];
        s0[c->st_qbd[l]] = a_qbd[l];
        s0[c->st_qg[l]]  = a_qg[l];
        s0[c->st_qd[l]]  = a_qd[l];
        s0[c->st_qs[l]]  = a_qs[l];
        s0[c->st_qb[l]]  = a_qb[l];

        int err = fast_ni_integrate(ckt, s0, s1, s2, ni_method, ni_order, ni_ag0, ni_ag1, ni_ag2, c->st_qb[l]);
        if (err) return err;
        err = fast_ni_integrate(ckt, s0, s1, s2, ni_method, ni_order, ni_ag0, ni_ag1, ni_ag2, c->st_qg[l]);
        if (err) return err;
        err = fast_ni_integrate(ckt, s0, s1, s2, ni_method, ni_order, ni_ag0, ni_ag1, ni_ag2, c->st_qd[l]);
        if (err) return err;
        a_cqb[l] = s0[c->st_cqb[l]];
        a_cqg[l] = s0[c->st_cqg[l]];
        a_cqd[l] = s0[c->st_cqd[l]];
        if (rbodyMod) {
            err = fast_ni_integrate(ckt, s0, s1, s2, ni_method, ni_order, ni_ag0, ni_ag1, ni_ag2, c->st_qbs[l]);
            if (err) return err;
            err = fast_ni_integrate(ckt, s0, s1, s2, ni_method, ni_order, ni_ag0, ni_ag1, ni_ag2, c->st_qbd[l]);
            if (err) return err;
            a_cqbs[l] = s0[c->st_cqbs[l]];
            a_cqbd[l] = s0[c->st_cqbd[l]];
        } else {
            a_cqbs[l] = a_cqbd[l] = 0.0;
        }
    }
    if (noncon_local) {
#pragma omp atomic
        ckt->CKTnoncon += noncon_local;
    }

    /* 30. Vectorized 8-wide RHS & Matrix Stamp Assembly (exact match to line860..line1000) */
    v8d cqgate = v8d::load(a_cqg);
    v8d cqbody = v8d::load(a_cqb);
    v8d cqdrn  = v8d::load(a_cqd);
    v8d ceqqg  = cqgate - gcggb * vgb + gcgdb * vbd + gcgsb * vbs;
    v8d ceqqd  = cqdrn  - gcdgb * vgb + (gcddb + gcdbdb) * vbd - gcdbdb * vbd_jct + gcdsb * vbs;
    v8d ceqqb  = cqbody - gcbgb * vgb + gcbdb * vbd + gcbsb * vbs;
    v8d ceqqjs = rbodyMod ? (v8d::load(a_cqbs) + gcsbsb * vbs_jct) : v8d(0.0);
    v8d ceqqjd = rbodyMod ? (v8d::load(a_cqbd) + gcdbdb * vbd_jct) : v8d(0.0);

    v8d vtype = v8d::load(c->type);
    v8d Gm_s   = v8_sel(m_fwd, Gm, -Gm);
    v8d Gmbs_s = v8_sel(m_fwd, Gmb, -Gmb);
    v8d FwdSum = v8_sel(m_fwd, Gm_s + Gmbs_s, v8d(0.0));
    v8d RevSum = v8_sel(m_fwd, v8d(0.0), -(Gm_s + Gmbs_s));

    v8d ceqdrn = v8_sel(m_fwd,
        vtype * (cdrain - Gds * vds - Gm_s * vgs - Gmbs_s * vbs),
       -vtype * (cdrain + Gds * vds + Gm_s * vgd + Gmbs_s * vbd));
    v8d ceqbd = v8_sel(m_fwd,
        vtype * (Isub + Igidl - (Gbd + Ggidld) * vds - (Gbg + Ggidlg) * vgs - (Gbb + Ggidlb) * vbs),
        vtype * (Igidl - Ggidld * vds - Ggidlg * vgs - Ggidlb * vbs));
    v8d ceqbs = v8_sel(m_fwd,
        vtype * (Igisl + Ggisls * vds - Ggislg * vgd - Ggislb * vbd),
        vtype * (Isub + Igisl + (Gbd + Ggisls) * vds - (Gbg + Ggislg) * vgd - (Gbb + Ggislb) * vbd));

    v8d gbbdp  = v8_sel(m_fwd, -Gbd, Gbd + Gbg + Gbb);
    v8d gbbsp  = v8_sel(m_fwd, Gbd + Gbg + Gbb, -Gbd);
    v8d gbdpg  = v8_sel(m_fwd, Gbg, v8d(0.0));
    v8d gbdpdp = v8_sel(m_fwd, Gbd, v8d(0.0));
    v8d gbdpb  = v8_sel(m_fwd, Gbb, v8d(0.0));
    v8d gbdpsp = -(gbdpg + gbdpdp + gbdpb);
    v8d gbspg  = v8_sel(m_fwd, v8d(0.0), Gbg);
    v8d gbspdp = v8_sel(m_fwd, v8d(0.0), -(Gbg + Gbd + Gbb));
    v8d gbspb  = v8_sel(m_fwd, v8d(0.0), Gbb);
    v8d gbspsp = v8_sel(m_fwd, v8d(0.0), Gbd);

    v8d gIstotg(0.0), gIstotd(0.0), gIstots(0.0), gIstotb(0.0), Istoteq(0.0);
    v8d gIdtotg(0.0), gIdtotd(0.0), gIdtots(0.0), gIdtotb(0.0), Idtoteq(0.0);
    if (igcMod) {
        gIstotg = v8_sel(m_fwd, gIgsg + gIgcsg, gIgsg + gIgcdg);
        gIstotd = v8_sel(m_fwd, gIgcsd, gIgcds);
        gIstots = v8_sel(m_fwd, gIgss + gIgcss, gIgss + gIgcdd);
        gIstotb = v8_sel(m_fwd, gIgcsb, gIgcdb);
        Istoteq = v8_sel(m_fwd,
            vtype * (Igs + Igcs - gIstotg * vgs - gIgcsd * vds - gIgcsb * vbs),
            vtype * (Igs + Igcd - gIgsg * vgs - gIgcdg * vgd + gIgcdd * vds - gIgcdb * vbd));
        gIdtotg = v8_sel(m_fwd, gIgdg + gIgcdg, gIgdg + gIgcsg);
        gIdtotd = v8_sel(m_fwd, gIgdd + gIgcdd, gIgdd + gIgcss);
        gIdtots = v8_sel(m_fwd, gIgcds, gIgcsd);
        gIdtotb = v8_sel(m_fwd, gIgcdb, gIgcsb);
        Idtoteq = v8_sel(m_fwd,
            vtype * (Igd + Igcd - gIgdg * vgd - gIgcdg * vgs - gIgcdd * vds - gIgcdb * vbs),
            vtype * (Igd + Igcs - (gIgdg + gIgcsg) * vgd + gIgcsd * vds - gIgcsb * vbd));
    }
    v8d gIbtotg(0.0), gIbtotd(0.0), gIbtots(0.0), gIbtotb(0.0), Ibtoteq(0.0);
    if (igbMod) {
        gIbtotg = gIgbg;
        gIbtotd = v8_sel(m_fwd, gIgbd, gIgbs);
        gIbtots = v8_sel(m_fwd, gIgbs, gIgbd);
        gIbtotb = gIgbb;
        Ibtoteq = v8_sel(m_fwd,
            vtype * (Igb - gIgbg * vgs - gIgbd * vds - gIgbb * vbs),
            vtype * (Igb - gIgbg * vgd + gIgbd * vds - gIgbb * vbd));
    }
    v8d gIgtotg = gIstotg + gIdtotg + gIbtotg;
    v8d gIgtotd = gIstotd + gIdtotd + gIbtotd;
    v8d gIgtots = gIstots + gIdtots + gIbtots;
    v8d gIgtotb = gIstotb + gIdtotb + gIbtotb;
    v8d Igtoteq = Istoteq + Idtoteq + Ibtoteq;

    v8d ceqgstot(0.0), ceqgdtot(0.0);
    v8d gstots_m = gstots - gstot;
    v8d gdtotd_m = gdtotd - gdtot;
    if (rdsMod) {
        ceqgstot =  vtype * (gstotd * vds + gstotg * vgs + gstotb * vbs);
        ceqgdtot = -vtype * (gdtotd * vds + gdtotg * vgs + gdtotb * vbs);
    } else {
        gstots_m = gdtotd_m = v8d(0.0);
    }

    v8d ceqjs = vtype * (cbs - gbs * vbs_jct);
    v8d ceqjd = vtype * (cbd - gbd * vbd_jct);
    ceqqg  *= vtype;
    ceqqd  *= vtype;
    ceqqb  *= vtype;
    ceqqjs *= vtype;
    ceqqjd *= vtype;

    v8d vm = v8d::load(c->m);
    v8d gjbd = rbodyMod ? v8d(0.0) : gbd;
    v8d gjbs = rbodyMod ? v8d(0.0) : gbs;
    v8d gdpr = rdsMod   ? v8d(0.0) : v8d::load(c->drainCond);
    v8d gspr = rdsMod   ? v8d(0.0) : v8d::load(c->sourceCond);

    /* Compute all pre-signed & pre-folded RHS & Matrix stamps in ZMM registers */
    alignas(64) double r_dp[8], r_gp[8], r_bp[8], r_sp[8], r_db[8], r_sb[8], r_d[8], r_s[8];
    ( vm * (ceqjd - ceqbd + ceqgdtot - ceqdrn - ceqqd + Idtoteq)).store(r_dp);
    (-vm * (ceqqg + Igtoteq)).store(r_gp);
    if (!rbodyMod) {
        (vm * (ceqbd + ceqbs - ceqjd - ceqjs - ceqqb + Ibtoteq)).store(r_bp);
        (vm * (ceqdrn - ceqbs + ceqjs + ceqqg + ceqqb + ceqqd - ceqgstot + Istoteq)).store(r_sp);
    } else {
        (-vm * (ceqjd + ceqqjd)).store(r_db);
        ( vm * (ceqbd + ceqbs - ceqqb + Ibtoteq)).store(r_bp);
        (-vm * (ceqjs + ceqqjs)).store(r_sb);
        ( vm * (ceqdrn - ceqbs + ceqjs + ceqqd + ceqqg + ceqqb + ceqqjd + ceqqjs - ceqgstot + Istoteq)).store(r_sp);
    }
    if (rdsMod) {
        (-vm * ceqgdtot).store(r_d);
        ( vm * ceqgstot).store(r_s);
    }

    alignas(64) double m34[8], m35[8], m36[8], m37[8];
    alignas(64) double m38[8], m39[8], m40[8], m41[8], m42[8], m43[8];
    alignas(64) double m44[8], m45[8], m46[8], m47[8], m48[8], m49[8], m50[8];
    alignas(64) double m51[8], m52[8], m53[8], m54[8], m55[8], m56[8], m57[8];
    alignas(64) double m58[8], m59[8], m60[8], m61[8];
    alignas(64) double m78[8], m79[8], m80[8], m81[8], m82[8], m83[8];
    alignas(64) double m84[8], m85[8], m86[8], m88[8], m89[8], m90[8], m91[8];
    alignas(64) double m92[8], m93[8], m94[8], m95[8];

    (vm * (gcggb + gIgtotg)).store(m34);
    (vm * (gcgdb + gIgtotd)).store(m35);
    (vm * (gcgsb + gIgtots)).store(m36);
    (vm * (gcgbb + gIgtotb)).store(m37);

    if (rdsMod) {
        (vm * gdtotg).store(m38);
        (vm * gdtots).store(m39);
        (vm * gdtotb).store(m40);
        (vm * gstotd).store(m41);
        (vm * gstotg).store(m42);
        (vm * gstotb).store(m43);
    }

    ( vm * (gdpr + Gds + gbd - gdtotd_m + RevSum + gcddb + gbdpdp - gIdtotd + Ggidld)).store(m44);
    (-vm * (gdpr + gdtot)).store(m45);
    ( vm * (Gm_s + gcdgb - gdtotg + gbdpg - gIdtotg + Ggidlg)).store(m46);
    (-vm * (Gds + gdtots + gIdtots + FwdSum - gcdsb - gbdpsp + Ggidlg + Ggidld + Ggidlb)).store(m47);
    (-vm * (gjbd + gdtotb - Gmbs_s - gcdbb - gbdpb + gIdtotb - Ggidlb)).store(m48);
    (-vm * (gdpr - gdtotd_m)).store(m49);
    ( vm * (gdpr + gdtot)).store(m50);

    (-vm * (Gds + gstotd + RevSum - gcsdb - gbspdp + gIstotd + Ggisls + Ggislg + Ggislb)).store(m51);
    ( vm * (gcsgb - Gm_s - gstotg + gbspg - gIstotg + Ggislg)).store(m52);
    ( vm * (gspr + Gds + gbs - gstots_m + FwdSum + gcssb + gbspsp - gIstots + Ggisls)).store(m53);
    (-vm * (gspr + gstot)).store(m54);
    (-vm * (gjbs + gstotb + Gmbs_s - gcsbb - gbspb + gIstotb - Ggislb)).store(m55);
    (-vm * (gspr - gstots_m)).store(m56);
    ( vm * (gspr + gstot)).store(m57);

    v8d grbpd = v8d::load(c->grbpd);
    v8d grbps = v8d::load(c->grbps);
    v8d grbpb = v8d::load(c->grbpb);
    v8d grbdb = v8d::load(c->grbdb);
    v8d grbsb = v8d::load(c->grbsb);
    v8d rb_diag = rbodyMod ? (grbpd + grbps + grbpb) : v8d(0.0);

    (vm * (gcbdb - gjbd + gbbdp - gIbtotd - Ggidld + Ggislg + Ggisls + Ggislb)).store(m58);
    (vm * (gcbgb - Gbg - gIbtotg - Ggidlg - Ggislg)).store(m59);
    (vm * (gcbsb - gjbs + gbbsp - gIbtots + Ggidlg + Ggidld + Ggidlb - Ggisls)).store(m60);
    (vm * (gjbd + gjbs + gcbbb - Gbb - gIbtotb - Ggidlb - Ggislb + rb_diag)).store(m61);

    if (rbodyMod) {
        ( vm * (gcdbdb - gbd)).store(m78);
        (-vm * (gbs - gcsbsb)).store(m79);
        ( vm * (gcdbdb - gbd)).store(m80);
        ( vm * (gbd - gcdbdb + grbpd + grbdb)).store(m81);
        (-vm * grbpd).store(m82);
        (-vm * grbdb).store(m83);
        (-vm * grbpd).store(m84);
        (-vm * grbpb).store(m85);
        (-vm * grbps).store(m86);
        ( vm * (gcsbsb - gbs)).store(m88);
        (-vm * grbps).store(m89);
        (-vm * grbsb).store(m90);
        ( vm * (gbs - gcsbsb + grbps + grbsb)).store(m91);
        (-vm * grbdb).store(m92);
        (-vm * grbpb).store(m93);
        (-vm * grbsb).store(m94);
        ( vm * (grbsb + grbdb + grbpb)).store(m95);
    }

    alignas(64) double a_gcap_tot[8];
    (vm * (v8_abs(gcggb) + v8_abs(gcgdb) + v8_abs(gcgsb) +
           v8_abs(gcdgb) + v8_abs(gcddb) + v8_abs(gcdsb) +
           v8_abs(gcbgb) + v8_abs(gcbdb) + v8_abs(gcbsb) +
           v8_abs(gcdbdb) + v8_abs(gcsbsb))).store(a_gcap_tot);

    double vtol_bp_base = 0.1 * ckt->CKTvoltTol;
    if (vtol_bp_base > g_b4v5_bypass_vtol) vtol_bp_base = g_b4v5_bypass_vtol;
    if (vtol_bp_base < 1.0e-10) vtol_bp_base = 1.0e-10;
    const double rel_bp = ckt->CKTreltol;
    const double abs_bp = ckt->CKTabstol;

    for (int l = 0; l < 8; ++l) {
        BSIM4v5instance *h = c->inst[l];
        h->BSIM4v5rhsdPrime = r_dp[l];
        h->BSIM4v5rhsgPrime = r_gp[l];
        h->BSIM4v5rhsbPrime = r_bp[l];
        h->BSIM4v5rhssPrime = r_sp[l];
        if (rbodyMod) {
            h->BSIM4v5rhsdb = r_db[l];
            h->BSIM4v5rhssb = r_sb[l];
        }
        if (rdsMod) {
            h->BSIM4v5rhsd = r_d[l];
            h->BSIM4v5rhss = r_s[l];
        }
        h->BSIM4v5_34 = m34[l]; h->BSIM4v5_35 = m35[l]; h->BSIM4v5_36 = m36[l]; h->BSIM4v5_37 = m37[l];
        if (rdsMod) {
            h->BSIM4v5_38 = m38[l]; h->BSIM4v5_39 = m39[l]; h->BSIM4v5_40 = m40[l];
            h->BSIM4v5_41 = m41[l]; h->BSIM4v5_42 = m42[l]; h->BSIM4v5_43 = m43[l];
        }
        h->BSIM4v5_44 = m44[l]; h->BSIM4v5_45 = m45[l]; h->BSIM4v5_46 = m46[l]; h->BSIM4v5_47 = m47[l];
        h->BSIM4v5_48 = m48[l]; h->BSIM4v5_49 = m49[l]; h->BSIM4v5_50 = m50[l];
        h->BSIM4v5_51 = m51[l]; h->BSIM4v5_52 = m52[l]; h->BSIM4v5_53 = m53[l]; h->BSIM4v5_54 = m54[l];
        h->BSIM4v5_55 = m55[l]; h->BSIM4v5_56 = m56[l]; h->BSIM4v5_57 = m57[l];
        h->BSIM4v5_58 = m58[l]; h->BSIM4v5_59 = m59[l]; h->BSIM4v5_60 = m60[l]; h->BSIM4v5_61 = m61[l];
        if (rbodyMod) {
            h->BSIM4v5_78 = m78[l]; h->BSIM4v5_79 = m79[l]; h->BSIM4v5_80 = m80[l]; h->BSIM4v5_81 = m81[l];
            h->BSIM4v5_82 = m82[l]; h->BSIM4v5_83 = m83[l]; h->BSIM4v5_84 = m84[l]; h->BSIM4v5_85 = m85[l];
            h->BSIM4v5_86 = m86[l]; h->BSIM4v5_88 = m88[l]; h->BSIM4v5_89 = m89[l]; h->BSIM4v5_90 = m90[l];
            h->BSIM4v5_91 = m91[l]; h->BSIM4v5_92 = m92[l]; h->BSIM4v5_93 = m93[l]; h->BSIM4v5_94 = m94[l];
            h->BSIM4v5_95 = m95[l];
        }
        /* Precompute exact per-lane safe dv bound covering all 7 BSIM4v5convTest branches
         * (with factor 2 for delvgd/delvbd) plus m-scaled capacitive charge conservation! */
        double dv_lim = vtol_bp_base;
        auto tighten = [&](double g_err, double i_ref, double sc) {
            if (g_err > 1.0e-30) {
                double d = sc * (rel_bp * i_ref + abs_bp) / g_err;
                if (d < dv_lim) dv_lim = d;
            }
        };
        const int is_fwd_l = ((m_fwd >> l) & 1);
        const double igidl_l = c->has_gidl ? a_Igidl[l] : 0.0;
        const double igisl_l = c->has_gidl ? a_Igisl[l] : 0.0;
        const double id_tot = is_fwd_l
            ? std::fabs(a_cd[l] + a_csub[l] - a_cbd[l] + igidl_l)
            : std::fabs(a_cd[l] + a_cbd[l] - igidl_l);
        double g_d = 2.0 * (std::fabs(a_gm[l]) + std::fabs(a_gmb[l]) + std::fabs(a_gbd[l])) +
                     std::fabs(a_gds[l]) + std::fabs(a_gbgs[l]) + std::fabs(a_gbds[l]) + std::fabs(a_gbbs[l]);
        double g_b = 2.0 * (std::fabs(a_gbd[l]) + std::fabs(a_gbs[l]) +
                            std::fabs(a_gbbs[l]) + std::fabs(a_gbgs[l]) + std::fabs(a_gbds[l]));
        if (c->has_gidl) {
            double gg_d = 2.0 * (std::fabs(a_ggidld[l]) + std::fabs(a_ggidlg[l]) +
                                 std::fabs(a_ggidlb[l]) + std::fabs(a_ggidls[l]));
            double gg_s = 2.0 * (std::fabs(a_ggisls[l]) + std::fabs(a_ggislg[l]) +
                                 std::fabs(a_ggislb[l]) + std::fabs(a_ggisld[l]));
            g_d += gg_d;
            g_b += gg_d + gg_s;
        }
        tighten(g_d, id_tot, 0.25);
        const double ib_tot = std::fabs(a_cbs[l] + a_cbd[l] - igidl_l - igisl_l - a_csub[l]);
        tighten(g_b, ib_tot, 0.25);
        if (rdsMod) {
            double ises = std::fabs(a_gstot[l] * vses_a[l]);
            double gses = std::fabs(a_gstot[l]) + std::fabs(a_gstotd[l]) + std::fabs(a_gstotg[l]) + std::fabs(a_gstotb[l]);
            tighten(gses, ises, 0.25);
            double vded_l = vdes_a[l] - vds_a[l];
            double ided = std::fabs(a_gdtot[l] * vded_l);
            double gded = 2.0 * std::fabs(a_gdtot[l]) + std::fabs(a_gdtotd[l]) + std::fabs(a_gdtotg[l]) + std::fabs(a_gdtotb[l]);
            tighten(gded, ided, 0.25);
        }
        if (igcMod) {
            double igs_tot = std::fabs(a_Igs[l] + (is_fwd_l ? a_Igcs[l] : a_Igcd[l]));
            double igd_tot = std::fabs(a_Igd[l] + (is_fwd_l ? a_Igcd[l] : a_Igcs[l]));
            double gigs = 2.0 * (std::fabs(a_gIgsg[l]) + std::fabs(a_gIgcsg[l]) + std::fabs(a_gIgcsd[l]) +
                                 std::fabs(a_gIgcsb[l]) + std::fabs(a_gIgcdg[l]) + std::fabs(a_gIgcdd[l]) + std::fabs(a_gIgcdb[l]));
            double gigd = 2.0 * (std::fabs(a_gIgdg[l]) + std::fabs(a_gIgcdg[l]) + std::fabs(a_gIgcdd[l]) +
                                 std::fabs(a_gIgcdb[l]) + std::fabs(a_gIgcsg[l]) + std::fabs(a_gIgcsd[l]) + std::fabs(a_gIgcsb[l]));
            tighten(gigs, igs_tot, 0.25);
            tighten(gigd, igd_tot, 0.25);
        }
        if (igbMod) {
            double gigb = 2.0 * (std::fabs(a_gIgbg[l]) + std::fabs(a_gIgbd[l]) + std::fabs(a_gIgbb[l]));
            tighten(gigb, std::fabs(a_Igb[l]), 0.25);
        }
        double icap_m = c->m[l] * (std::fabs(a_cqg[l]) + std::fabs(a_cqd[l]) + std::fabs(a_cqb[l]) +
                                   std::fabs(a_cqbs[l]) + std::fabs(a_cqbd[l]));
        double gkcl_m = c->m[l] * (g_d + g_b) + a_gcap_tot[l];
        tighten(gkcl_m, c->m[l] * id_tot + icap_m, 0.10);
        c->last_dv_max[l] = dv_lim;
    }
    {
        int any_chk = 0;
        for (int l = 0; l < 8; ++l) any_chk |= check_a[l];
        c->last_time   = ckt->CKTtime;
        c->last_delta  = ckt->CKTdelta;
        c->last_ag0    = ag0_s;
        c->last_ag1    = ckt->CKTag[1];
        c->last_ag2    = ckt->CKTag[2];
        c->last_gmin   = gmin;
        c->last_s0     = s0;
        c->last_s1     = s1;
        c->last_order  = ckt->CKTorder;
        c->last_method = ckt->CKTintegrateMethod;
        c->last_valid  = (!any_chk && !is_pred_secant) ? 1 : 0;
    }
    return OK;
}

static inline int eval_chunk_simd8(B4v5Simd8Chunk * __restrict__ c, CKTcircuit *ckt) {
    if (c->rbodyMod == 1 && c->rdsMod == 0 && c->igcMod == 0 && c->igbMod == 0)
        return eval_chunk_simd8_tpl<1, 0, 0, 0>(c, ckt);
    if (c->rbodyMod == 0 && c->rdsMod == 1 && c->igcMod == 1 && c->igbMod == 1)
        return eval_chunk_simd8_tpl<0, 1, 1, 1>(c, ckt);
    if (c->rbodyMod == 0 && c->rdsMod == 0 && c->igcMod == 0 && c->igbMod == 0)
        return eval_chunk_simd8_tpl<0, 0, 0, 0>(c, ckt);
    if (c->rbodyMod == 0 && c->rdsMod == 1 && c->igcMod == 0 && c->igbMod == 0)
        return eval_chunk_simd8_tpl<0, 1, 0, 0>(c, ckt);
    return eval_chunk_simd8_tpl<-1, -1, -1, -1>(c, ckt);
}

static void verify_chunk_against_scalar(B4v5Simd8Chunk *c, CKTcircuit *ckt, double &max_rel, double &max_abs, int &n_bad) {
    /* Snapshot inputs, run scalar, compare vs SIMD8! */
    struct Snap {
        double vds, vgs, vbs, vbd, vdbs, vdbd, vsbs, vses, vdes;
        double qb, qg, qd, qs, qbs, qbd, cqb, cqg, cqd, cqbs, cqbd;
        double von;
    } sn[8];
    double *s0 = ckt->CKTstate0;
    for (int l = 0; l < 8; ++l) {
        sn[l] = { s0[c->st_vds[l]], s0[c->st_vgs[l]], s0[c->st_vbs[l]], s0[c->st_vbd[l]],
                  s0[c->st_vdbs[l]], s0[c->st_vdbd[l]], s0[c->st_vsbs[l]], s0[c->st_vses[l]], s0[c->st_vdes[l]],
                  s0[c->st_qb[l]], s0[c->st_qg[l]], s0[c->st_qd[l]], s0[c->st_qs[l]], s0[c->st_qbs[l]], s0[c->st_qbd[l]],
                  s0[c->st_cqb[l]], s0[c->st_cqg[l]], s0[c->st_cqd[l]], s0[c->st_cqbs[l]], s0[c->st_cqbd[l]],
                  c->inst[l]->BSIM4v5von };
    }
    int saved_noncon = ckt->CKTnoncon;

    /* Run scalar */
    double sc_vals[8][34];
    for (int l = 0; l < 8; ++l) {
        BSIM4v5instance *h = c->inst[l];
        BSIM4v5LoadOMP(h, ckt);
        double *o = sc_vals[l];
        o[0]=h->BSIM4v5cd; o[1]=h->BSIM4v5gm; o[2]=h->BSIM4v5gds; o[3]=h->BSIM4v5gmbs;
        o[4]=h->BSIM4v5rhsdPrime; o[5]=h->BSIM4v5rhsgPrime; o[6]=h->BSIM4v5rhsbPrime; o[7]=h->BSIM4v5rhssPrime;
        o[8]=h->BSIM4v5_34; o[9]=h->BSIM4v5_35; o[10]=h->BSIM4v5_36; o[11]=h->BSIM4v5_37;
        o[12]=h->BSIM4v5_44; o[13]=h->BSIM4v5_45; o[14]=h->BSIM4v5_46; o[15]=h->BSIM4v5_47;
        o[16]=h->BSIM4v5_48; o[17]=h->BSIM4v5_51; o[18]=h->BSIM4v5_52; o[19]=h->BSIM4v5_53;
        o[20]=h->BSIM4v5_55; o[21]=h->BSIM4v5_58; o[22]=h->BSIM4v5_59; o[23]=h->BSIM4v5_60;
        o[24]=h->BSIM4v5_61; o[25]=s0[c->st_qg[l]]; o[26]=s0[c->st_qd[l]]; o[27]=s0[c->st_qb[l]];
        o[28]=h->BSIM4v5_38; o[29]=h->BSIM4v5_41; o[30]=h->BSIM4v5rhsd; o[31]=h->BSIM4v5rhss;
        o[32]=h->BSIM4v5_81; o[33]=h->BSIM4v5_91;
    }

    /* Restore inputs */
    ckt->CKTnoncon = saved_noncon;
    for (int l = 0; l < 8; ++l) {
        s0[c->st_vds[l]] = sn[l].vds; s0[c->st_vgs[l]] = sn[l].vgs; s0[c->st_vbs[l]] = sn[l].vbs;
        s0[c->st_vbd[l]] = sn[l].vbd; s0[c->st_vdbs[l]] = sn[l].vdbs; s0[c->st_vdbd[l]] = sn[l].vdbd;
        s0[c->st_vsbs[l]] = sn[l].vsbs; s0[c->st_vses[l]] = sn[l].vses; s0[c->st_vdes[l]] = sn[l].vdes;
        s0[c->st_qb[l]] = sn[l].qb; s0[c->st_qg[l]] = sn[l].qg; s0[c->st_qd[l]] = sn[l].qd;
        s0[c->st_qs[l]] = sn[l].qs; s0[c->st_qbs[l]] = sn[l].qbs; s0[c->st_qbd[l]] = sn[l].qbd;
        s0[c->st_cqb[l]] = sn[l].cqb; s0[c->st_cqg[l]] = sn[l].cqg; s0[c->st_cqd[l]] = sn[l].cqd;
        s0[c->st_cqbs[l]] = sn[l].cqbs; s0[c->st_cqbd[l]] = sn[l].cqbd;
        c->inst[l]->BSIM4v5von = sn[l].von;
    }

    /* Run SIMD8 */
    eval_chunk_simd8(c, ckt);

    static const char *fnames[34] = {
        "cd","gm","gds","gmbs","rhsdP","rhsgP","rhsbP","rhssP",
        "_34","_35","_36","_37","_44","_45","_46","_47",
        "_48","_51","_52","_53","_55","_58","_59","_60",
        "_61","qg","qd","qb","_38","_41","rhsd","rhss","_81","_91"
    };
    for (int l = 0; l < 8; ++l) {
        BSIM4v5instance *h = c->inst[l];
        double sv[34] = {
            h->BSIM4v5cd, h->BSIM4v5gm, h->BSIM4v5gds, h->BSIM4v5gmbs,
            h->BSIM4v5rhsdPrime, h->BSIM4v5rhsgPrime, h->BSIM4v5rhsbPrime, h->BSIM4v5rhssPrime,
            h->BSIM4v5_34, h->BSIM4v5_35, h->BSIM4v5_36, h->BSIM4v5_37,
            h->BSIM4v5_44, h->BSIM4v5_45, h->BSIM4v5_46, h->BSIM4v5_47,
            h->BSIM4v5_48, h->BSIM4v5_51, h->BSIM4v5_52, h->BSIM4v5_53,
            h->BSIM4v5_55, h->BSIM4v5_58, h->BSIM4v5_59, h->BSIM4v5_60,
            h->BSIM4v5_61, s0[c->st_qg[l]], s0[c->st_qd[l]], s0[c->st_qb[l]],
            c->rdsMod ? h->BSIM4v5_38 : 0.0, c->rdsMod ? h->BSIM4v5_41 : 0.0,
            c->rdsMod ? h->BSIM4v5rhsd : 0.0, c->rdsMod ? h->BSIM4v5rhss : 0.0,
            c->rbodyMod ? h->BSIM4v5_81 : 0.0, c->rbodyMod ? h->BSIM4v5_91 : 0.0
        };
        for (int f = 0; f < 34; ++f) {
            if ((f >= 28 && f <= 31 && !c->rdsMod) || (f >= 32 && !c->rbodyMod)) continue;
            double da = std::fabs(sv[f] - sc_vals[l][f]);
            double denom = std::fmax(1.0e-18, std::fmax(std::fabs(sv[f]), std::fabs(sc_vals[l][f])));
            double dr = da / denom;
            if (da > max_abs) max_abs = da;
            if (dr > max_rel) max_rel = dr;
            if (dr > 1.0e-9 && da > 1.0e-15) {
                if (n_bad < 10) {
                    fprintf(stderr, "  [SIMD8 MISMATCH] inst=%s mode=%d field=%s scalar=%.12e simd8=%.12e rel=%.2e\n",
                        h->BSIM4v5name ? (const char*)h->BSIM4v5name : "?", h->BSIM4v5mode, fnames[f], sc_vals[l][f], sv[f], dr);
                }
                n_bad++;
            }
        }
    }
}

} /* anonymous namespace */

static __attribute__((noinline)) int BSIM4v5_simd8_load_omp_only_avx512(
    GENmodel *inModel, CKTcircuit *ckt, void (*post_omp_fn)(void *), void *post_omp_ctx) {
    b4v5_simd8_init_env();
    if (!g_simd8_en) return -1;
    if (!(ckt->CKTmode & MODETRAN)) return -1;
    if (ckt->CKTmode & (MODEINITTRAN | MODEINITSMSIG | MODEINITJCT | MODEDCOP | MODEDCTRANCURVE | MODEINITFIX))
        return -1;

    BSIM4v5model *head = (BSIM4v5model *) inModel;
    if (!head || !head->BSIM4v5InstanceArray || head->BSIM4v5InstCount < 8) return -1;

    unsigned long long cur_gen = ngspice_ckt_cache_gen();
    if (g_plan.cached_ckt != ckt ||
        g_plan.cached_temp != ckt->CKTtemp ||
        g_plan.cached_gen != cur_gen ||
        g_plan.head_model != head ||
        g_plan.first_inst != head->BSIM4v5InstanceArray[0] ||
        g_plan.inst_count != head->BSIM4v5InstCount) {
        build_plan(head, ckt, cur_gen);
    }
    if (g_plan.chunks.empty()) return -1;

    const int n_chunks = (int) g_plan.chunks.size();
    const int n_fb = (int) g_plan.fallback.size();
    int error = 0;

    if (g_simd8_verify && g_simd8_verify_cnt < 3) {
        double max_rel = 0.0, max_abs = 0.0;
        int n_bad = 0;
        for (int ci = 0; ci < n_chunks; ++ci) {
            verify_chunk_against_scalar(g_plan.chunks[ci], ckt, max_rel, max_abs, n_bad);
        }
        for (int fi = 0; fi < n_fb; ++fi) {
            int e = BSIM4v5LoadOMP(g_plan.fallback[fi], ckt);
            if (e) error = e;
        }
        if (post_omp_fn) post_omp_fn(post_omp_ctx);
        fprintf(stderr, "[ngspice-cuDSS L1-B2 VERIFY iter=%d] chunks=%d (%d MOS) max_rel=%.3e max_abs=%.3e mismatches=%d\n",
            g_simd8_verify_cnt, n_chunks, n_chunks * 8, max_rel, max_abs, n_bad);
        g_simd8_verify_cnt++;
        return error;
    }

    if (n_chunks >= 16 || post_omp_fn != nullptr) {
#pragma omp parallel
        {
#pragma omp for schedule(guided, 4) nowait
            for (int ci = 0; ci < n_chunks; ++ci) {
                int e = eval_chunk_simd8(g_plan.chunks[ci], ckt);
                if (e) {
#pragma omp atomic write
                    error = e;
                }
            }
            if (n_fb > 0) {
#pragma omp for schedule(guided, 4) nowait
                for (int fi = 0; fi < n_fb; ++fi) {
                    int e = BSIM4v5LoadOMP(g_plan.fallback[fi], ckt);
                    if (e) {
#pragma omp atomic write
                        error = e;
                    }
                }
            }
            if (post_omp_fn) {
#pragma omp barrier
                post_omp_fn(post_omp_ctx);
            }
        }
    } else {
        for (int ci = 0; ci < n_chunks; ++ci) {
            int e = eval_chunk_simd8(g_plan.chunks[ci], ckt);
            if (e) error = e;
        }
        for (int fi = 0; fi < n_fb; ++fi) {
            int e = BSIM4v5LoadOMP(g_plan.fallback[fi], ckt);
            if (e) error = e;
        }
    }
    return error;
}

extern "C"
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("no-avx512f,no-avx512dq,no-avx512bw,no-avx512vl")))
#endif
int BSIM4v5_simd8_load_omp_only(GENmodel *inModel, CKTcircuit *ckt) {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    static int cpu_ok = -1;
    if (cpu_ok < 0) {
        __builtin_cpu_init();
        cpu_ok = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) ? 1 : 0;
    }
    if (!cpu_ok) return -1;
#endif
    return BSIM4v5_simd8_load_omp_only_avx512(inModel, ckt, nullptr, nullptr);
}

extern "C"
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
__attribute__((target("no-avx512f,no-avx512dq,no-avx512bw,no-avx512vl")))
#endif
int BSIM4v5_simd8_load_and_gather(GENmodel *inModel, CKTcircuit *ckt,
                                  void (*post_omp_fn)(void *), void *post_omp_ctx) {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    static int cpu_ok = -1;
    if (cpu_ok < 0) {
        __builtin_cpu_init();
        cpu_ok = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) ? 1 : 0;
    }
    if (!cpu_ok) return -1;
#endif
    return BSIM4v5_simd8_load_omp_only_avx512(inModel, ckt, post_omp_fn, post_omp_ctx);
}

#else

extern "C" int BSIM4v5_simd8_load_omp_only(GENmodel *inModel, CKTcircuit *ckt) {
    (void) inModel; (void) ckt;
    return -1;
}

extern "C" int BSIM4v5_simd8_load_and_gather(GENmodel *inModel, CKTcircuit *ckt,
                                             void (*post_omp_fn)(void *), void *post_omp_ctx) {
    (void) inModel; (void) ckt; (void) post_omp_fn; (void) post_omp_ctx;
    return -1;
}

#endif
