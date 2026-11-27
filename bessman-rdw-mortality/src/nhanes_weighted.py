# -----------------------------------------------------------------------------
# Definitions: NHANES survey-weighted, design-based Cox models (Binder linearisation)
# Source: notebooks/Final_run_with_all_corrections.ipynb (patch N-W)
# Code unchanged from the analysis run except Colab-only lines.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# PATCH N-W: NHANES SURVEY-WEIGHTED, DESIGN-BASED COX MODELS
# Run AFTER the "NHANES EXTERNAL REPLICATION - STANDALONE" cell (needs nhd, nh_covariates,
# _surface_cols, rcs_basis, OUTCOMES, BESSMAN_ORDER, BESSMAN_REF, KNOT_PCT, RDW_CUT,
# save_fig, fmt_ratio, NH_OUT, SEED).
#
# What changes versus the standalone cell
#   * Cox models are weighted by the pooled 7-cycle MEC weight (wt_pooled = WTMEC2YR / 7).
#   * Variances are design-based: Taylor linearisation of the weighted score equations
#     (Binder 1992; the same estimator as R survey::svycoxph), using the masked variance
#     strata (SDMVSTRA) and PSUs (SDMVPSU). CIs and p-values use t with
#     df = (number of PSUs - number of strata), as NCHS recommends.
#   * Anaemic adults are a domain (subpopulation) of NHANES: all PSUs that contain domain
#     members are kept. Strata left with a single PSU are centred on the grand mean
#     (equivalent to survey.lonely.psu = "adjust"); the count is printed.
#   * Ties: weighted Breslow (Efron is not defined for sampling weights in most software;
#     with ~860 deaths over 180 monthly time points the difference is negligible - the
#     unweighted Breslow-vs-Efron check is printed).
#   * Nested-model questions (Table 24b) become design-based Wald tests (F-adjusted),
#     because a weighted pseudo-likelihood cannot be used for likelihood-ratio tests or AIC.
#   * PAF (REVISED): survey-weighted standardisation (g-computation) from the weighted Cox
#     model for deaths by 5 and 10 years, instead of Miettinen's formula with the HR;
#     CI from a Rao-Wu rescaling bootstrap of PSUs within strata.
#   * Self-check (REVISED): reports every coefficient and stops the cell if the estimator
#     does not reproduce statsmodels; sparse covariates are handled in the NHANES cell
#     (NH_MIN_EVENTS / nh_set_covariate_rules).
#   * The repeated-CV prediction comparison (Table 24c) is NOT re-run weighted: it assesses
#     predictive performance in the sample, not a population parameter.
# Outputs: results/nhanes/ tables 23b_w, 23c_w, 24b_w, 23d (weighted vs unweighted),
#          fig17w_nhanes_splines_weighted, and nhanes_weighted.zip
# =============================================================================
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

N_BOOT_PAF_W = 200
# REVISION: the self-check now stops the cell if the estimator does not reproduce
# statsmodels (unit weights) and a row-duplicated fit (integer weights).
SELF_CHECK_TOL = {"beta": 1e-3, "se": 0.02}
STRICT_SELF_CHECK = True


class SurveyCox:
    """Weighted Breslow Cox model with design-based (linearisation) variance."""

    def __init__(self, time, event, X, w, strata, psu):
        X = np.asarray(X, float)
        o = np.argsort(-np.asarray(time, float), kind="mergesort")      # descending time
        self.o = o
        t = np.asarray(time, float)[o]
        self.e = np.asarray(event).astype(bool)[o]
        self.X = X[o]
        self.w = np.asarray(w, float)[o]
        self.strata = np.asarray(strata)[o]
        self.psu = np.asarray(psu)[o]
        self.last = np.searchsorted(-t, -t, side="right") - 1          # end of tie block
        self.p = X.shape[1]

    def _pieces(self, beta):
        lp = self.X @ beta
        c = lp.max()
        r = np.exp(lp - c)                                             # scaled exp(lp)
        wr = self.w * r
        cs0 = np.cumsum(wr)
        cs1 = np.cumsum(wr[:, None] * self.X, axis=0)
        ev = np.where(self.e)[0]
        L = self.last[ev]
        S0, S1 = cs0[L], cs1[L]
        m = S1 / S0[:, None]
        we = self.w[ev]
        return lp, c, r, wr, ev, L, S0, m, we

    def _stats(self, beta):
        lp, c, r, wr, ev, L, S0, m, we = self._pieces(beta)
        ll = (we * (lp[ev] - c - np.log(S0))).sum()
        grad = (we[:, None] * (self.X[ev] - m)).sum(0)
        a = np.zeros(len(r))
        np.add.at(a, L, we / S0)
        ci = np.cumsum(a[::-1])[::-1]                                  # sum over risk sets containing i
        H = (self.X * (wr * ci)[:, None]).T @ self.X - (m * we[:, None]).T @ m
        return ll, grad, H                                             # H = observed information

    def fit(self, max_iter=50, tol=1e-9):
        beta = np.zeros(self.p)
        ll, g, H = self._stats(beta)
        for _ in range(max_iter):
            step = np.linalg.solve(H + 1e-10 * np.eye(self.p), g)
            s = 1.0
            while True:
                nb = beta + s * step
                nll, ng, nH = self._stats(nb)
                if nll >= ll - 1e-10 or s < 1e-4:
                    break
                s /= 2
            conv = abs(nll - ll) < tol
            beta, ll, g, H = nb, nll, ng, nH
            if conv:
                break
        self.beta, self.ll, self.info = beta, ll, H
        self.vcov = self._design_vcov()
        return self

    def score_residuals(self):
        """Per-subject contributions U_i (weighted) to the score, sorted order."""
        lp, c, r, wr, ev, L, S0, m, we = self._pieces(self.beta)
        n = len(r)
        a = np.zeros(n)
        b = np.zeros((n, self.p))
        np.add.at(a, L, we / S0)
        np.add.at(b, L, (we / S0)[:, None] * m)
        ci = np.cumsum(a[::-1])[::-1]
        Mi = np.cumsum(b[::-1], axis=0)[::-1]
        res = -(r[:, None] * (self.X * ci[:, None] - Mi))              # compensator part
        mm = np.zeros((n, self.p))
        mm[ev] = self.X[ev] - m                                        # event part
        return self.w[:, None] * (mm + res)

    def _design_vcov(self):
        D = self.score_residuals() @ np.linalg.inv(self.info)          # influence functions
        df = pd.DataFrame(D)
        df["h"], df["j"] = self.strata, self.psu
        z = df.groupby(["h", "j"]).sum()                               # PSU totals
        V = np.zeros((self.p, self.p))
        grand = z.values.mean(0)
        self.n_single = 0
        for h, zh in z.groupby(level=0):
            nh = len(zh)
            if nh == 1:                                                # lonely PSU -> "adjust"
                self.n_single += 1
                d = zh.values - grand
                V += d.T @ d
                continue
            d = zh.values - zh.values.mean(0)
            V += nh / (nh - 1) * d.T @ d
        self.n_psu, self.n_strata = len(z), z.index.get_level_values(0).nunique()
        self.dfree = max(self.n_psu - self.n_strata, 1)
        return V

    def summary(self, names):
        se = np.sqrt(np.diag(self.vcov))
        tq = stats.t.ppf(0.975, self.dfree)
        tval = self.beta / se
        p = 2 * stats.t.sf(np.abs(tval), self.dfree)
        return pd.DataFrame({"beta": self.beta, "se": se, "HR": np.exp(self.beta),
                             "lo": np.exp(self.beta - tq * se), "hi": np.exp(self.beta + tq * se),
                             "p": p}, index=list(names))

    def wald(self, idx):
        """Design-based Wald test of beta[idx] = 0, F-adjusted (Korn & Graubard)."""
        b = self.beta[idx]
        V = self.vcov[np.ix_(idx, idx)]
        chi = float(b @ np.linalg.solve(V, b))
        k, dd = len(idx), self.dfree
        F = chi / k * (dd - k + 1) / dd
        return chi, k, F, stats.f.sf(F, k, dd - k + 1)


def _design(d):
    return d.wt_pooled.values, d.strata.values, d.psu.values


def wcox(d, X, t, e):
    w, h, j = _design(d)
    X = pd.DataFrame(X).reset_index(drop=True)
    return SurveyCox(d[t].values, d[e].values, X.values, w, h, j).fit(), list(X.columns)


# ---------------------------------------------------------------- self-checks (fast)
def _self_check(d):
    """(1) unit weights + one PSU per person reproduces statsmodels Breslow betas and robust SEs;
    (2) integer weights reproduce a row-duplicated unweighted fit; (3) Breslow vs Efron."""
    t, e = OUTCOMES["All-cause death, full follow-up"]
    groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    X = pd.DataFrame({b: (d.bessman == b).astype(float) for b in groups}).reset_index(drop=True)
    X = pd.concat([X, nh_covariates(d).reset_index(drop=True)], axis=1)
    n = len(d)
    sc = SurveyCox(d[t].values, d[e].values, X.values, np.ones(n), np.zeros(n), np.arange(n)).fit()
    ref = PHReg(d[t].values, X.values, status=d[e].values, ties="breslow").fit(groups=np.arange(n))
    efr = PHReg(d[t].values, X.values, status=d[e].values, ties="efron").fit()
    rob = np.sqrt(np.diag(ref.cov_params())) * np.sqrt(n / (n - 1))   # n/(n-1) small-sample factor
    rng = np.random.default_rng(SEED)
    k = rng.integers(1, 4, n)
    rep = np.repeat(np.arange(n), k)
    sc2 = SurveyCox(d[t].values, d[e].values, X.values, k, np.zeros(n), np.arange(n)).fit()
    ref2 = PHReg(d[t].values[rep], X.values[rep], status=d[e].values[rep], ties="breslow").fit()
    # REVISION: per-coefficient report, so a failure names the column responsible
    detail = pd.DataFrame({
        "Covariate": X.columns,
        "Deaths with covariate = 1 (binary only)": [int(d[e].values[X[c].values == 1].sum())
                                                    if set(np.unique(X[c])) <= {0.0, 1.0} else np.nan
                                                    for c in X.columns],
        "beta SurveyCox": sc.beta, "beta statsmodels": np.asarray(ref.params),
        "|diff| check 1": np.abs(sc.beta - np.asarray(ref.params)),
        "SE ratio vs robust": np.sqrt(np.diag(sc.vcov)) / rob,
        "|diff| check 2": np.abs(sc2.beta - np.asarray(ref2.params))})
    d1, d2 = detail["|diff| check 1"].max(), detail["|diff| check 2"].max()
    se_dev = np.abs(detail["SE ratio vs robust"] - 1).max()
    d3 = np.abs(sc.beta[:5] - np.asarray(efr.params)[:5]).max()
    print(f"check 1  max |beta - statsmodels Breslow| = {d1:.2e}; max |SE ratio - 1| vs robust = {se_dev:.3f}")
    print(f"check 2  max |beta(weights) - beta(duplicated rows)| = {d2:.2e}")
    print(f"check 3  Bessman log-HR, Breslow vs Efron (unweighted): max diff = {d3:.4f}")
    ok = (d1 < SELF_CHECK_TOL["beta"]) and (d2 < SELF_CHECK_TOL["beta"]) and \
         np.isfinite(se_dev) and (se_dev < SELF_CHECK_TOL["se"]) and (np.abs(sc.beta).max() < 10)
    print("SELF-CHECK", "PASSED" if ok else "FAILED")
    if not ok:
        display(detail.round(4))
        msg = ("Weighted Cox self-check failed - see the per-covariate table above. Large |beta| on a "
               "covariate means it has no stable estimate: either ~0 deaths in one level (raise "
               "NH_MIN_EVENTS) or near-identical columns, e.g. missing-indicators flagging the same "
               "people (lower NH_MISS_OVERLAP). Change it in the NHANES cell, rerun that cell, then this one.")
        if STRICT_SELF_CHECK:
            raise RuntimeError(msg)
        print("WARNING:", msg)
    return detail


# ---------------------------------------------------------------- Table 23b (weighted)
def nh_bessman_hr_w(d):
    groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    d = d.reset_index(drop=True)
    E = pd.DataFrame({b: (d.bessman == b).astype(float) for b in groups})
    rows = []
    for oname, (t, e) in OUTCOMES.items():
        for label, X in [("Unadjusted", E), ("Adjusted", pd.concat([E, nh_covariates(d).reset_index(drop=True)], axis=1))]:
            f, names = wcox(d, X, t, e)
            s = f.summary(names)
            for g in groups:
                hr, p = fmt_ratio(s.loc[g, "HR"], s.loc[g, "lo"], s.loc[g, "hi"], s.loc[g, "p"])
                m = d.bessman == g
                rows.append([oname, label, g, int(m.sum()), int(d[e][m].sum()),
                             f"{100 * d.wt_pooled[m].sum() / d.wt_pooled.sum():.1f}", hr, p])
    print(f"design: {f.n_strata} strata, {f.n_psu} PSUs, df = {f.dfree}, single-PSU strata = {f.n_single}")
    return pd.DataFrame(rows, columns=["Outcome", "Model", f"Group (ref: {BESSMAN_REF})", "n (unweighted)",
                                       "Deaths (unweighted)", "Weighted %", "Weighted HR (95% CI)", "p (design-based)"])


# ---------------------------------------------------------------- Table 24b (weighted Wald)
def nh_surface_wald_w(d):
    d = d.reset_index(drop=True)
    cov = nh_covariates(d).reset_index(drop=True)
    mk, rk = np.percentile(d.MCV, KNOT_PCT), np.percentile(d.RDW, KNOT_PCT)
    S_add, n_add = _surface_cols(d.MCV.values, d.RDW.values, mk, rk, interaction=False)
    S_int, n_int = _surface_cols(d.MCV.values, d.RDW.values, mk, rk, interaction=True)
    SA, SI = pd.DataFrame(S_add, columns=n_add), pd.DataFrame(S_int, columns=n_int)
    micro, macro = (d.MCV < 80).astype(float), (d.MCV > 100).astype(float)
    high = (d.RDW > RDW_CUT).astype(float)
    MB = pd.DataFrame({"Microcytic": micro, "Macrocytic": macro, "RDW_high": high})
    MBI = MB.assign(MicroxRDW=micro * high, MacroxRDW=macro * high)   # = Bessman 6 cells, reparametrised
    B = _bessman_dummies(d)
    B = B.loc[:, B.std() > 0]
    lin = pd.DataFrame({"MCV": d.MCV, "RDW": d.RDW})
    mcv_s, rdw_s = [c for c in n_add if c.startswith("MCV")], [c for c in n_add if c.startswith("RDW")]
    nonlin = [c for c in n_add if not c.endswith("_s0")]
    qs = [("MCV and RDW jointly (any association)", SA, n_add),
          ("MCV added to RDW", SA, mcv_s),
          ("RDW added to MCV", SA, rdw_s),
          ("MCV x RDW interaction (non-additivity)", SI, [c for c in n_int if c.startswith("MCVxRDW")]),
          ("Bessman cell interaction (class x RDW)", MBI, ["MicroxRDW", "MacroxRDW"]),
          ("Information lost by Bessman categorisation", pd.concat([B, SA], axis=1), n_add),
          ("Non-linearity of MCV and RDW", SA, nonlin)]
    rows = []
    for oname, (t, e) in OUTCOMES.items():
        for q, E, test in qs:
            X = pd.concat([E.reset_index(drop=True), cov], axis=1)
            X = X.loc[:, X.std() > 0]
            f, names = wcox(d, X, t, e)
            idx = [names.index(c) for c in test if c in names]
            chi, k, F, p = f.wald(idx)
            rows.append([oname, q, k, chi, F, f.dfree, p])
    return pd.DataFrame(rows, columns=["Outcome", "Question", "Terms tested", "Wald chi2",
                                       "F (adjusted)", "Design df", "p (design-based)"])


# ---------------------------------------------------------------- Table 23c (weighted PAF)
def nh_paf_w(d, n_boot=N_BOOT_PAF_W):
    """REVISION: survey-weighted STANDARDISED PAF (g-computation from the weighted Cox model,
    weighted Breslow baseline; std_paf_cox from the NHANES cell) for deaths by 5 and 10 years,
    replacing Miettinen's formula with the HR. CI: Rao-Wu rescaling bootstrap of PSUs."""
    groups = [b for b in BESSMAN_ORDER if b != BESSMAN_REF]
    t, e = OUTCOMES["All-cause death, full follow-up"]
    d = d.reset_index(drop=True)
    sets = {g: [g] for g in groups}
    sets["All non-reference groups"] = groups

    def once(dd, w):
        dd = dd.assign(wt_pooled=w)
        keep = w > 0
        dd = dd[keep].reset_index(drop=True)
        E = pd.DataFrame({b: (dd.bessman == b).astype(float) for b in groups})
        X = pd.concat([E, nh_covariates(dd).reset_index(drop=True)], axis=1)
        X = X.loc[:, X.std() > 0]
        f, names = wcox(dd, X, t, e)
        return {h: std_paf_cox(dd[t].values, dd[e].values, X, f.beta, sets, hz, w=dd.wt_pooled.values)
                for h, hz in PAF_HORIZONS.items()}

    est = once(d, d.wt_pooled.values)
    # Rao-Wu rescaling bootstrap: in each stratum draw n_h - 1 PSUs with replacement,
    # multiply the weights of drawn PSUs by n_h / (n_h - 1) x (times drawn)
    rng = np.random.default_rng(SEED)
    psu_id = d.strata.astype(str) + "_" + d.psu.astype(str)
    by_h = psu_id.groupby(d.strata.values).agg(lambda s: sorted(s.unique()))
    bs = []
    for _ in range(n_boot):
        mult = {}
        for h, ps in by_h.items():
            nh = len(ps)
            if nh < 2:
                mult.update({p: 1.0 for p in ps})
                continue
            draw = rng.choice(ps, nh - 1, replace=True)
            cnt = pd.Series(draw).value_counts()
            mult.update({p: nh / (nh - 1) * cnt.get(p, 0) for p in ps})
        w = d.wt_pooled.values * psu_id.map(mult).values
        try:
            bs.append(once(d, w))
        except Exception:
            pass
    rows = []
    for g in sets:
        r = [g]
        for h in PAF_HORIZONS:
            arr = np.array([b[h][g][0] for b in bs])
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            r += [f"{100 * est[h][g][0]:.1f} ({100 * lo:.1f} to {100 * hi:.1f})",
                  f"{est[h][g][1] / 1e3:,.0f}"]
        rows.append(r)
    print(f"PAF bootstrap: {len(bs)}/{n_boot} replicates succeeded")
    cols = ["Group"]
    for h in PAF_HORIZONS:
        cols += [f"Weighted standardised PAF, deaths by {h}, % (95% CI)",
                 f"Excess deaths by {h}, US population estimate (thousands)"]
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------- Figure 17w
def nh_spline_plot_w(d, outdir):
    t, e = OUTCOMES["All-cause death, full follow-up"]
    d = d.reset_index(drop=True)
    mk, rk = np.percentile(d.MCV, KNOT_PCT), np.percentile(d.RDW, KNOT_PCT)
    S, n = _surface_cols(d.MCV.values, d.RDW.values, mk, rk, False)
    X = pd.concat([pd.DataFrame(S, columns=n), nh_covariates(d).reset_index(drop=True)], axis=1)
    f, names = wcox(d, X, t, e)
    beta, V = f.beta[:6], f.vcov[:6, :6]
    tq = stats.t.ppf(0.975, f.dfree)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (var, sl, kn, ref, cuts) in zip(axes, [("MCV", slice(0, 3), mk, 90.0, (80, 100)),
                                                    ("RDW", slice(3, 6), rk, 13.5, (RDW_CUT,))]):
        grid = np.linspace(*np.percentile(d[var], [1, 99]), 200)
        D = rcs_basis(grid, kn) - rcs_basis([ref], kn)
        lp = D @ beta[sl]
        se = np.sqrt(np.einsum("ij,jk,ik->i", D, V[sl, sl], D))
        ax.fill_between(grid, np.exp(lp - tq * se), np.exp(lp + tq * se), color="#577590", alpha=.2, lw=0)
        ax.plot(grid, np.exp(lp), color="#577590")
        ax.axhline(1, color="k", lw=.7)
        for c in cuts:
            ax.axvline(c, color="grey", ls="--", lw=.8)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 0.75, 1, 1.5, 2, 3, 4]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(f"{var} ({'fL' if var == 'MCV' else '%'})")
        ax.set_ylabel(f"Adjusted HR (ref {ref:g})")
        ax.grid(alpha=.3)
    fig.suptitle("NHANES 2005-2018 anaemic adults: all-cause mortality, survey-weighted, "
                 "MCV and RDW mutually adjusted", fontsize=10)
    fig.tight_layout()
    save_fig(fig, outdir, "fig17w_nhanes_splines_weighted")


# ---------------------------------------------------------------- run
