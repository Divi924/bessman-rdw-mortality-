# -----------------------------------------------------------------------------
# Stage 02: macrocytic aetiology (Tables 14-16, S2; Figures 10-11)
# Source: notebooks/SYMILE_Bessman_MCV_3_MODEL_final.ipynb (aetiology cell + Table 15/16 fix cell)
# The second half redefines within_macrocytic() (events-based filter) and regenerates Tables 15-16, as in the final run.
# Executed by run_pipeline.py in a single shared namespace (same semantics as the
# original Colab notebook); do not import this file as a stand-alone module.
# -----------------------------------------------------------------------------
# =============================================================================
# CELL A: Aetiology sub-phenotyping of macrocytic anaemia - definitions
# Run after the comorbidity cell (needs df, cm_flags, cm_key, DIAG_PATH, DICT_PATH,
# covariate_block, fit_both, save_fig, fmt_ratio from earlier cells).
# ICD codes from the index admission only; no prescriptions table is used.
# =============================================================================
EXTRA_FLAGS = {
    # chemotherapy / drug-related marrow suppression or macrocytosis:
    # chemo- or drug-induced pancytopenia, anaemia due to antineoplastic chemotherapy,
    # adverse effect of antineoplastic/immunosuppressive drugs or anticonvulsants,
    # encounter for chemotherapy / immunotherapy
    "chemo_drug": {10: r"D61810|D61811|D6481|T451X5|T42[0-7]X5|Z5111|Z5112",
                   9:  r"28411|28412|2853|E9331|E936|V5811|V5812"},
}

# Hierarchical assignment: a patient goes to the FIRST group whose flags are present.
# Order = from causes that most fully explain macrocytosis + cytopenia to the least.
AETIOLOGY_RULES = [
    ("Marrow disorder / haem malignancy", ["mds", "aplastic_anaemia", "other_marrow_failure",
                                           "haem_malignancy"]),
    ("Chemotherapy / drug-related",       ["chemo_drug"]),
    ("Haemolysis",                        ["haemolytic_anaemia"]),
    ("B12 / folate deficiency",           ["b12_folate_deficiency"]),
    ("Alcohol / liver disease",           ["alcohol_use", "liver_disease"]),
    ("Hypothyroidism",                    ["hypothyroidism"]),
]
UNEXPLAINED = "No coded cause"
AET_ORDER = [r[0] for r in AETIOLOGY_RULES] + [UNEXPLAINED]
MIN_EVENTS = 10   # groups with fewer 1-year deaths are merged into "Other coded cause" for models


def build_extra_flags(df, key, diag_path, patterns):
    """0/1 flags per admission (or patient) for extra ICD patterns, plus codes that hit."""
    ids = set(df[key].dropna().astype("int64"))
    parts = []
    for ch in pd.read_csv(diag_path, usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
                          dtype={"icd_code": str}, chunksize=1_000_000):
        parts.append(ch[ch[key].isin(ids)])
    dx = pd.concat(parts, ignore_index=True)
    dx["icd_code"] = dx.icd_code.str.strip().str.upper()
    out = pd.DataFrame({key: sorted(ids)})
    hits = []
    for name, pat in patterns.items():
        m = np.zeros(len(dx), bool)
        for ver, rx in pat.items():
            m |= (dx.icd_version == ver).values & dx.icd_code.str.match(f"(?:{rx})", na=False).values
        out[name] = out[key].isin(set(dx.loc[m, key])).astype(int)
        h = dx.loc[m].groupby(["icd_version", "icd_code"])[key].nunique().reset_index(name="patients")
        h.insert(0, "flag", name)
        hits.append(h)
    return out, pd.concat(hits, ignore_index=True)


def assign_aetiology(d):
    """Hierarchical aetiology label + number of distinct cause groups present."""
    label = pd.Series(UNEXPLAINED, index=d.index, dtype=object)
    done = pd.Series(False, index=d.index)
    n_causes = pd.Series(0, index=d.index)
    for name, flags in AETIOLOGY_RULES:
        hit = d[flags].max(axis=1).astype(bool)
        n_causes += hit.astype(int)
        label[hit & ~done] = name
        done |= hit
    return pd.Categorical(label, AET_ORDER), n_causes


def reduced_block(d):
    """Smaller adjustment set for the macrocytic-only models (events per variable;
    bilirubin/albumin/INR are left out because they lie on the liver pathway)."""
    X = pd.DataFrame(index=d.index)
    X["age10"] = d.age10
    X["Female"] = d.female.astype(float)
    X["Emergency"] = d.emergency.astype(float)
    X["Hemoglobin"] = d.Hemoglobin.fillna(d.Hemoglobin.median())
    X["Multilineage"] = d.multilineage.astype(float)
    return X


def model_groups(m):
    """Aetiology for modelling: sparse coded groups (< MIN_EVENTS 1-year deaths) merged
    into 'Other coded cause'."""
    ev = m.groupby("aetiology", observed=True).event_1y.sum()
    small = [a for a, e in ev.items() if e < MIN_EVENTS and a != UNEXPLAINED]
    g = m.aetiology.astype(str).where(~m.aetiology.astype(str).isin(small), "Other coded cause")
    return g, small


def drop_sparse(d, g):
    """Groups still below MIN_EVENTS after merging cannot be modelled: drop those patients
    (reported, never silently pooled into the reference)."""
    ev = d.event_1y.groupby(g).sum()
    sparse = [a for a, e in ev.items() if e < MIN_EVENTS]
    keep = ~g.isin(sparse)
    if sparse:
        print(f"Excluded from model (<{MIN_EVENTS} 1-year deaths): "
              + ", ".join(f"{a} (n={int((g == a).sum())})" for a in sparse))
    return d[keep], g[keep]


# =============================================================================
# CELL B: Analysis functions
# =============================================================================
def _pct(k, n):
    return f"{int(k)} ({100 * k / n:.1f})" if n else ""


def _med(s):
    s = s.dropna()
    return f"{s.median():.1f} [{s.quantile(.25):.1f}-{s.quantile(.75):.1f}]" if len(s) else ""


def aetiology_table(m):
    """Descriptive profile of each macrocytic aetiology group + tests across groups."""
    rows = []
    for a in AET_ORDER:
        x = m[m.aetiology == a]
        if len(x) == 0:
            continue
        rows.append({
            "Aetiology": a, "n (%)": _pct(len(x), len(m)),
            "Age": _med(x.age), "MCV, fL": _med(x.MCV), "RDW, %": _med(x.RDW),
            "Hb, g/dL": _med(x.Hemoglobin), "Platelets": _med(x.Platelets), "WBC": _med(x.WBC),
            "Bilirubin": _med(x.Bilirubin), "Albumin": _med(x.Albumin),
            f"RDW >{RDW_CUT}%, n (%)": _pct(x.RDW_high.sum(), len(x)),
            "Multilineage cytopenia, n (%)": _pct(x.multilineage.sum(), len(x)),
            ">1 coded cause, n (%)": _pct((x.n_causes > 1).sum(), len(x)),
            "In-hospital deaths, n (%)": _pct(x.death_inhosp.sum(), len(x)),
            "1-year deaths, n (%)": _pct(x.event_1y.sum(), len(x)),
        })
    tab = pd.DataFrame(rows)
    present = [a for a in AET_ORDER if (m.aetiology == a).any()]
    tests = []
    for col in ["age", "MCV", "RDW", "Hemoglobin", "Platelets", "WBC", "Bilirubin", "Albumin"]:
        vals = [m.loc[m.aetiology == a, col].dropna() for a in present]
        vals = [v for v in vals if len(v) > 0]
        tests.append([col, "Kruskal-Wallis", stats.kruskal(*vals)[1]])
    for col in ["RDW_high", "multilineage", "death_inhosp", "event_1y"]:
        ct = pd.crosstab(m.aetiology.astype(str), m[col])
        tests.append([col, "Chi-square", stats.chi2_contingency(ct.values)[1]])
    return tab, pd.DataFrame(tests, columns=["Variable", "Test", "p"])


def aetiology_vs_normocytic(dA):
    """Whole cohort: each macrocytic aetiology group (and microcytic) vs normocytic,
    adjusted with the primary covariate block."""
    d = dA.copy()
    mac = d[d.MCV_class == "Macrocytic"]
    g, small = model_groups(mac)
    d["expo"] = d.MCV_class.astype(str)
    d.loc[g.index, "expo"] = "Macrocytic: " + g
    d, _ = drop_sparse(d, d.expo)
    levels = ["Microcytic"] + [f"Macrocytic: {a}" for a in AET_ORDER + ["Other coded cause"]
                               if (d.expo == f"Macrocytic: {a}").any()]
    E = pd.DataFrame({l: (d.expo == l).astype(float) for l in levels}, index=d.index)
    X = pd.concat([E, covariate_block(d)], axis=1)
    X = X.loc[:, X.std() > 0]
    res = fit_both(d, X, [l for l in levels if l in X.columns])
    out = []
    for r in res:
        msk = d.expo == r[0]
        out.append([r[0], int(msk.sum()), int(d.death_inhosp[msk].sum()),
                    int(d.event_1y[msk].sum())] + r[1:])
    cols = ["Group (ref: Normocytic)", "n", "In-hospital deaths", "1-year deaths",
            "OR in-hospital (95% CI)", "p_OR", "HR 1-year (95% CI)", "p_HR"]
    return pd.DataFrame(out, columns=cols), small


def within_macrocytic(m):
    """Macrocytic patients only.
    Model 1: hierarchical aetiology groups vs 'No coded cause' (+ RDW heterogeneity).
    Model 2: non-hierarchical - every cause group as its own 0/1 term, mutually adjusted."""
    g, small = model_groups(m)
    mh, gh = drop_sparse(m, g)
    # reference = 'No coded cause'; if it was too sparse to keep, the largest group instead
    ref = UNEXPLAINED if (gh == UNEXPLAINED).any() else gh.value_counts().index[0]
    levels = [a for a in AET_ORDER + ["Other coded cause"] if a != ref and (gh == a).any()]
    E = pd.DataFrame({l: (gh == l).astype(float) for l in levels}, index=mh.index)
    E["RDW heterogeneous"] = mh.RDW_high.astype(float)
    X = pd.concat([E, reduced_block(mh)], axis=1)
    X = X.loc[:, X.std() > 0]
    rows = [[f"Hierarchical (ref: {ref})"] + r
            for r in fit_both(mh, X, [c for c in E.columns if c in X.columns])]

    C = pd.DataFrame({name: m[flags].max(axis=1).astype(float) for name, flags in AETIOLOGY_RULES},
                     index=m.index)
    C = C.loc[:, C.sum() >= MIN_EVENTS]           # drop causes too rare to model
    C["RDW heterogeneous"] = m.RDW_high.astype(float)
    X2 = pd.concat([C, reduced_block(m)], axis=1)
    X2 = X2.loc[:, X2.std() > 0]
    rows += [["Non-hierarchical, mutually adjusted"] + r
             for r in fit_both(m, X2, [c for c in C.columns if c in X2.columns])]
    return pd.DataFrame(rows, columns=["Model", "Term", "OR in-hospital (95% CI)", "p_OR",
                                       "HR 1-year (95% CI)", "p_HR"])


AET_COLORS = ["#9c2c13", "#e76f51", "#f4a261", "#2a9d8f", "#577590", "#8e7dbe", "#6c757d",
              "#264653"]


def km_aetiology(m, outdir):
    g, _ = model_groups(m)
    order = [a for a in AET_ORDER[:-1] + ["Other coded cause", UNEXPLAINED] if (g == a).any()]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, a in enumerate(order):
        msk = (g == a).values
        t, s = kaplan_meier_estimator(m.event_1y.values[msk].astype(bool), m.time_1y.values[msk])
        ax.step(t, s, where="post", color=AET_COLORS[i % len(AET_COLORS)],
                ls="--" if a == UNEXPLAINED else "-", label=f"{a} (n={msk.sum()})")
    y = Surv.from_arrays(m.event_1y.astype(bool).values, m.time_1y.values)
    chi, p = compare_survival(y, g.values)
    ax.set_title(f"Macrocytic anaemia: 1-year survival by aetiology (log-rank p={p:.1e})")
    ax.set_xlabel("Days from admission")
    ax.set_ylabel("Survival probability")
    ax.set_xlim(0, 365)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=.3)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    save_fig(fig, outdir, "fig10_km_macrocytic_aetiology")
    return pd.DataFrame({"chi2": [chi], "p": [p]}, index=["log-rank macrocytic aetiology"])


def forest_aetiology(res, outdir):
    """Adjusted 1-year HR of each group vs normocytic anaemia."""
    gcol = "Group (ref: Normocytic)"
    est = res["HR 1-year (95% CI)"].str.extract(r"([\d.]+) \(([\d.]+)-([\d.]+)\)").astype(float)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(res) + 1.2))
    yy = np.arange(len(res))[::-1]
    for y_, (_, r), (hr, lo, hi) in zip(yy, res.iterrows(), est.values):
        col = COLORS["Microcytic"] if r[gcol] == "Microcytic" else COLORS["Macrocytic"]
        ax.errorbar(hr, y_, xerr=[[hr - lo], [hi - hr]], fmt="o", ms=4, color=col, capsize=2)
    ax.set_yticks(yy, [f"{g} (n={n})" for g, n in zip(res[gcol], res["n"])])
    ax.axvline(1, color="k", lw=.7)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 3, 4])
    ax.set_xticklabels(["0.5", "1", "2", "3", "4"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Adjusted HR, 1-year mortality (ref: normocytic anaemia)")
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout()
    save_fig(fig, outdir, "fig11_forest_macrocytic_aetiology")


# =============================================================================
# CELL C: Run
# =============================================================================
ex_flags, ex_codes = build_extra_flags(df, cm_key, DIAG_PATH, EXTRA_FLAGS)
if DICT_PATH and os.path.exists(DICT_PATH):
    _dd = pd.read_csv(DICT_PATH, dtype={"icd_code": str})
    _dd["icd_code"] = _dd.icd_code.str.strip().str.upper()
    ex_codes = ex_codes.merge(_dd, on=["icd_code", "icd_version"], how="left")
save(ex_codes, "tableS2_icd_codes_chemo_drug.csv")

dA = df.merge(cm_flags, on=cm_key, how="left").merge(ex_flags, on=cm_key, how="left")
_flags = sorted({f for _, fl in AETIOLOGY_RULES for f in fl})
dA[_flags] = dA[_flags].fillna(0).astype(int)
dA["aetiology"], dA["n_causes"] = assign_aetiology(dA)
macro = dA[dA.MCV_class == "Macrocytic"].copy()

# 1. Profile of each aetiology group
aet_tab, aet_tests = aetiology_table(macro)
save(aet_tab, "table14_macrocytic_aetiology_profile.csv")
save(aet_tests, "table14b_macrocytic_aetiology_tests.csv")
display(aet_tab)
display(aet_tests.round(4))

# 2. Overlap of causes (how often >1 cause group is coded) and aetiology x Bessman
overlap = macro.n_causes.value_counts().sort_index().rename_axis("Cause groups coded").to_frame("n")
overlap["%"] = (100 * overlap.n / len(macro)).round(1)
aet_bes = pd.crosstab(macro.aetiology, macro.bessman.astype(str), margins=True)
save(overlap.reset_index(), "table14c_macrocytic_cause_overlap.csv")
aet_bes.to_csv(os.path.join(OUTDIR, "table14d_aetiology_by_bessman.csv"))
display(overlap)
display(aet_bes)

# 3. Each aetiology group vs normocytic anaemia (whole cohort, primary covariates)
aet_vs_norm, merged = aetiology_vs_normocytic(dA)
save(aet_vs_norm, "table15_macrocytic_aetiology_vs_normocytic.csv")
print("Merged into 'Other coded cause' (<%d 1-year deaths):" % MIN_EVENTS, merged or "none")
display(aet_vs_norm)
forest_aetiology(aet_vs_norm, OUTDIR)
display(Image(os.path.join(OUTDIR, "fig11_forest_macrocytic_aetiology.png"), width=650))

# 4. Within macrocytic: hierarchical and non-hierarchical models
aet_within = within_macrocytic(macro)
save(aet_within, "table16_within_macrocytic_models.csv")
display(aet_within)

# 5. Survival by aetiology within macrocytic anaemia
aet_lr = km_aetiology(macro, OUTDIR)
aet_lr.to_csv(os.path.join(OUTDIR, "table16b_logrank_macrocytic_aetiology.csv"))
display(aet_lr)
display(Image(os.path.join(OUTDIR, "fig10_km_macrocytic_aetiology.png"), width=700))

# =============================================================================
# FIX: non-hierarchical model filtered causes by number of PATIENTS, not DEATHS,
# so causes with 0 in-hospital deaths (haemolysis) gave OR 0.00 (0.00-inf).
# Run this cell AFTER the aetiology cell (needs macro, dA, MIN_EVENTS, etc.).
# It redefines within_macrocytic and regenerates Tables 15 and 16 only.
# =============================================================================
MIN_INHOSP = 5   # fewer in-hospital deaths than this -> OR not estimable, not reported


def within_macrocytic(m):
    """Macrocytic patients only.
    Model 1: hierarchical aetiology groups vs 'No coded cause' (+ RDW heterogeneity).
    Model 2: non-hierarchical - every cause group as its own 0/1 term, mutually adjusted.
    Terms need >= MIN_EVENTS 1-year deaths; ORs need >= MIN_INHOSP in-hospital deaths."""
    rows = []

    # --- Model 1: hierarchical
    g, small = model_groups(m)
    mh, gh = drop_sparse(m, g)
    ref = UNEXPLAINED if (gh == UNEXPLAINED).any() else gh.value_counts().index[0]
    levels = [a for a in AET_ORDER + ["Other coded cause"] if a != ref and (gh == a).any()]
    E = pd.DataFrame({l: (gh == l).astype(float) for l in levels}, index=mh.index)
    E["RDW heterogeneous"] = mh.RDW_high.astype(float)
    X = pd.concat([E, reduced_block(mh)], axis=1)
    X = X.loc[:, X.std() > 0]
    terms = [c for c in E.columns if c in X.columns]
    for r in fit_both(mh, X, terms):
        msk = E[r[0]] == 1
        rows.append([f"Hierarchical (ref: {ref})", r[0], int(msk.sum()),
                     int(mh.death_inhosp[msk].sum()), int(mh.event_1y[msk].sum())] + r[1:])

    # --- Model 2: non-hierarchical, mutually adjusted
    C = pd.DataFrame({name: m[flags].max(axis=1).astype(float) for name, flags in AETIOLOGY_RULES},
                     index=m.index)
    deaths_1y = C.mul(m.event_1y.values, axis=0).sum()
    dropped = [c for c in C.columns if deaths_1y[c] < MIN_EVENTS]
    if dropped:
        print(f"Non-hierarchical model: dropped (<{MIN_EVENTS} 1-year deaths): "
              + ", ".join(f"{c} ({int(deaths_1y[c])} deaths)" for c in dropped))
    C = C.loc[:, deaths_1y >= MIN_EVENTS]
    C["RDW heterogeneous"] = m.RDW_high.astype(float)
    X2 = pd.concat([C, reduced_block(m)], axis=1)
    X2 = X2.loc[:, X2.std() > 0]
    terms2 = [c for c in C.columns if c in X2.columns]
    for r in fit_both(m, X2, terms2):
        msk = C[r[0]] == 1
        rows.append(["Non-hierarchical, mutually adjusted", r[0], int(msk.sum()),
                     int(m.death_inhosp[msk].sum()), int(m.event_1y[msk].sum())] + r[1:])

    out = pd.DataFrame(rows, columns=["Model", "Term", "n with term", "In-hospital deaths",
                                      "1-year deaths", "OR in-hospital (95% CI)", "p_OR",
                                      "HR 1-year (95% CI)", "p_HR"])
    few = out["In-hospital deaths"] < MIN_INHOSP
    out.loc[few, "OR in-hospital (95% CI)"] = "too few deaths"
    out.loc[few, "p_OR"] = ""
    return out


# --- Table 15: blank ORs for groups with too few in-hospital deaths
aet_vs_norm, merged = aetiology_vs_normocytic(dA)
few = aet_vs_norm["In-hospital deaths"] < MIN_INHOSP
aet_vs_norm.loc[few, "OR in-hospital (95% CI)"] = "too few deaths"
aet_vs_norm.loc[few, "p_OR"] = ""
save(aet_vs_norm, "table15_macrocytic_aetiology_vs_normocytic.csv")
display(aet_vs_norm)

# --- Table 16: corrected within-macrocytic models
aet_within = within_macrocytic(macro)
save(aet_within, "table16_within_macrocytic_models.csv")
display(aet_within)

# --- Check: no infinite or zero estimates left anywhere
for name, t in [("Table 15", aet_vs_norm), ("Table 16", aet_within)]:
    bad = t[t.astype(str).apply(lambda c: c.str.contains("inf|0.00 \\(0.00", regex=True)).any(axis=1)]
    print(f"{name}: {'OK - no infinite/zero estimates' if bad.empty else 'CHECK ROWS:'}")
    if not bad.empty:
        display(bad)
