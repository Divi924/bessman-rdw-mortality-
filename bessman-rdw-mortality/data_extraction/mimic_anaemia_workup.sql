-- Haematinic work-up flags per admission (MIMIC-IV hosp.labevents / d_labitems).
-- Source: WORKUP_SQL in src/novel_analyses.py. Export the result as anaemia_workup.csv (optional input for Table 20c).
SELECT le.hadm_id,
  MAX(CASE WHEN di.label ILIKE '%ferritin%'                    THEN 1 ELSE 0 END) AS ferritin,
  MAX(CASE WHEN di.label ILIKE ANY (ARRAY['iron','%transferrin%','%iron binding%'])
                                                               THEN 1 ELSE 0 END) AS iron_studies,
  MAX(CASE WHEN di.label ILIKE '%vitamin b12%'                 THEN 1 ELSE 0 END) AS b12,
  MAX(CASE WHEN di.label ILIKE '%folate%'                      THEN 1 ELSE 0 END) AS folate,
  MAX(CASE WHEN di.label ILIKE '%reticulocyte%'                THEN 1 ELSE 0 END) AS reticulocytes,
  MAX(CASE WHEN di.label ILIKE ANY (ARRAY['%haptoglobin%','%ld(ldh)%','%lactate dehydrogenase%'])
                                                               THEN 1 ELSE 0 END) AS haemolysis_screen
FROM mimiciv_hosp.labevents le
JOIN mimiciv_hosp.d_labitems di ON di.itemid = le.itemid
JOIN cohort_hadm c ON c.hadm_id = le.hadm_id   -- table of your 5,924 index hadm_ids
GROUP BY le.hadm_id;
