# Reproducing the Windows batch calculation

CSBJ-D-26-01200 · IVF Digital Twin 7.1 · Synthetic inputs only

This archive contains 24 hand-written scenarios, two labelled Windows reference exports and verification code. It contains no clinical records, software licence, executable, trained weights or key. You can check the reference exports using Python 3.11 or later with the standard library alone. Running the model requires separate authorised access to the indicated Windows x64 software and an active evaluation licence. Reviewers receive the access details with the response to the reviewers. The same kit is available in the folder reviewer_kit of https://github.com/embryossa/IVF-Digital-Twin (tag csbj-r1). Please keep the original CSV files unchanged.

## Check the references

From the extracted kit directory run the following commands.

    python verify_synthetic.py packaged reference_output_DT71_packaged.csv
    python verify_synthetic.py research reference_output_DT71.csv

These commands test the integrity of the supplied files. To check the model, use your own batch export in the last argument as described below.

## Reproduce a run

1. For the distributed package, place only the installer files and SHA256SUMS.txt in a clean directory. Run the following command with the actual path to that directory.

       python check_installer.py "C:\path\to\installer"

   Proceed only if the command prints PASS. The program files (setup executable and six data segments) must agree with the manifest. Differences in the accompanying text guides are listed for information and do not affect the program. This verifies agreement with a pinned manifest. Obtain the installer and licence through a trusted channel. The check alone cannot establish their origin.
2. Follow INSTALL-EN.txt for IVF-Digital-Twin-7.1-Setup.exe and its six data segments. Activate the application locally. Start from a clean profile and leave centre calibration off.
3. In Setup, select Batch patient calculations and import synthetic_batch_DT71.csv. Select CSV, calculate and save the exported file. The input sets 2,000 simulations and seed 42 per row. Use the original decimal points, blanks and zeroes.
4. Run the following command, replacing result.csv with the exported filename.

       python verify_synthetic.py packaged result.csv

   The research build used in the analysis has a different fingerprint. Use research only when that exact build is supplied. The two reference files agree on every other field for these scenarios. Additional builds require separate verification.
5. Check the printed build, row count and exact-match count. A byte match is a stronger result than passage within tolerance. In a discrepancy report include the build, calibration status, platform and failing synthetic fields. Never send a clinical export or licence.

## Expected behaviour and scope

The scenarios cover consultation, retrieval, fertilisation, blastocyst and PGT-A observations, as well as different sperm sources and attempt numbers. The accompanying scenario table describes the supplied information. Read the full 28-field reference for the expected output of each scenario.

- L3, L6 and L7 flags are active on all 24 rows. L5 and L5_used_in_fusion are active on 23. SYN-12 has zero 2PN. Absence of L5 here does not imply global failure.
- The no_transfer_confirmed flag is true in SYN-12, SYN-16, SYN-17 and SYN-20. The exported BEFE_per_transfer column is populated from the clinical summary. It is zero with blank range fields on those rows. Do not interpret that zero as an estimated probability conditional on a hypothetical transfer. Zero recorded blastocysts alone cannot identify the actual day of a transfer.
- IDs must be unique and complete. Column order and row order can change. The build, flags, timepoint, blank fields, scalar inputs echoed in the export and reliability must agree. Probability tolerance is 0.01 absolute and stage-median tolerance is one count. The clinical zero for a closed cycle is exact. Seed and simulation settings are checked via the original input bytes and are not independently attested by the output.
- An author-side run used the Windows batch service with the bundled Python runtime, then repeated the packaged calculation on the same computer in an isolated copy with a fresh profile. The repeated file was byte-identical. An independent installation by a reviewer is a separate test.

The comparison checks observable software behaviour for these inputs. It does not estimate clinical accuracy, demonstrate computational identity for other inputs or reproduce the clinical cohorts.
