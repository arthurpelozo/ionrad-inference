# Documentation index

- [RESEARCH_RECORD.md](RESEARCH_RECORD.md): technical record of v3 and v4 (history, decisions, results, open problems and next steps).
- [DATA_AND_ARTIFACTS.md](DATA_AND_ARTIFACTS.md): input data, hashes and files kept outside git.
- `decisions/`: one note per decision, in the order of the versions. They were written at the time of each step and were not rewritten later, so older notes may describe plans that changed.

Paths inside the notes start at the root of the repository. The last four notes are the best place to start.

| Version | Note | Language | Subject |
|---|---|---|---|
| v1 | [PUBLICATION_READINESS_AUDIT](decisions/PUBLICATION_READINESS_AUDIT.md) | English | Why the first version and its catalogue were withdrawn |
| v3 | [GALAXY_PARAMETERS](decisions/GALAXY_PARAMETERS.md) | English | Meaning and range of the fitted parameters |
| v3.9 | [MODEL_ASSUMPTIONS_LITERATURE_REVIEW](decisions/MODEL_ASSUMPTIONS_LITERATURE_REVIEW.md) | English | Physical assumptions checked against the literature |
| v3.2 | [DOMAIN_VALIDATION_V32](decisions/DOMAIN_VALIDATION_V32.md) | English | Whether the model grid covers the observed lines |
| v3.9 | [PREBATCH_TECHNICAL_AUDIT_V39](decisions/PREBATCH_TECHNICAL_AUDIT_V39.md) | Portuguese | Technical audit before the first real galaxies |
| v4.0.2 | [V402_INTERVAL_CALIBRATION_DECISION](decisions/V402_INTERVAL_CALIBRATION_DECISION.md) | Portuguese | Calibration of the reported intervals |
| v4.0.3 | [EXACT_STAGE100_V403_DECISION](decisions/EXACT_STAGE100_V403_DECISION.md) | English | First 100 real galaxies, which did not pass (89 of 100 valid) |
| v4.0.3 | [PHYSICS_EXTENSION_STRATEGY_V403](decisions/PHYSICS_EXTENSION_STRATEGY_V403.md) | English | Which extra physical quantities are worth adding |
| v4.0.4 | [MCMC_CEILING_DIAGNOSTIC_V404](decisions/MCMC_CEILING_DIAGNOSTIC_V404.md) | English | Whether longer chains would fix the failed cases |
| v4.0.4 | [SAMPLER_BENCHMARK_V404](decisions/SAMPLER_BENCHMARK_V404.md) | English | Choice of Nautilus as the sampler |
| v4.0.6 | [EXPANDED_RECOVERY_V406_DIAGNOSIS](decisions/EXPANDED_RECOVERY_V406_DIAGNOSIS.md) | English | Recovery tests with other physics (the ionization parameter fails) |
| v4.1.0 | [DIG_AND_SCOPE_DECISION_V410](decisions/DIG_AND_SCOPE_DECISION_V410.md) | English | Diffuse gas, and the reduced list of reported quantities |
| v4.1.0 | [MEMORY_CRASH_DIAGNOSIS_V410](decisions/MEMORY_CRASH_DIAGNOSIS_V410.md) | English | Memory exhaustion in long runs and the safe runner |
| v4.1.0 | [REFERENCE_STAGE1000_V410_COMPLETION](decisions/REFERENCE_STAGE1000_V410_COMPLETION.md) | English | Completion of the 1,000 reference fits |
| v4.1.1 | [ACCELERATED_METHOD_PROTOCOL_V411](decisions/ACCELERATED_METHOD_PROTOCOL_V411.md) | English | Protocol for testing a faster method |
| v4.1.7 | [ACCELERATED_VALIDATION_DECISION_V417](decisions/ACCELERATED_VALIDATION_DECISION_V417.md) | English | The faster method fails, and the full catalogue is not authorized |
| v4.1.9.1 | [POPULATION_ASSOCIATION_DIAGNOSIS_V4191](decisions/POPULATION_ASSOCIATION_DIAGNOSIS_V4191.md) | Portuguese | The O/H–N/O trend can come from the selection |
| v4.2.0.1 | [SELECTION_POSITIVITY_DECISION_V4201](decisions/SELECTION_POSITIVITY_DECISION_V4201.md) | Portuguese | Why simple selection weights are not enough |
| v4.2.1 | [CONDITIONAL_HARDNESS_RESULTS_V421](decisions/CONDITIONAL_HARDNESS_RESULTS_V421.md) | Portuguese | Hardness of the ionizing spectrum, per galaxy only |
| v4.2.2 | [SCIENTIFIC_SCOPE_REASSESSMENT_V422](decisions/SCIENTIFIC_SCOPE_REASSESSMENT_V422.md) | Portuguese | What is new compared with existing methods |
| v4.2.2 | [EXTERNAL_VALIDATION_DECISION_V422](decisions/EXTERNAL_VALIDATION_DECISION_V422.md) | Portuguese | O/H in reverse order against three published methods, and the hold |
| v4.2.3 | [AURORAL_VALIDATION_DECISION_V423](decisions/AURORAL_VALIDATION_DECISION_V423.md) | English | Agreement with direct temperatures, and its limits |
| v4.2.4 | [PPC_RESCORING_V424](decisions/PPC_RESCORING_V424.md) | English | Correction of the fit-quality check |
| v4.2.4 | [BRANCH_DIAGNOSIS_V424](decisions/BRANCH_DIAGNOSIS_V424.md) | English | Why O/H falls with stellar mass |
| v4.2.4 | [HCM_COMPARISON_V424](decisions/HCM_COMPARISON_V424.md) | English | Comparison with HII-CHI-mistry, which does not choose between the two O/H solutions |
