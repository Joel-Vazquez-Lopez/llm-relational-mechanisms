# Identifying-information inventory

Report only: no identifying strings were removed or replaced. Scan covers every tracked UTF-8 text file in the repository, including root result JSONs/logs, paper materials, scripts and frozen protocols. Line numbers refer to the committed text layout; minified JSON records may occupy a single very long line. `PATH` means the filename itself contains an identifying string. A match is a candidate for review, not an instruction to redact a frozen record.

The scan includes the author-name spellings, GitHub/local username, Hugging Face username, cluster username, cluster/project ID, cluster name, institution and email patterns defined in [identifying_information.py](analysis/identifying_information.py). Source code containing those search patterns is included. This report and its CSV are excluded to avoid recursive self-matches. Git history, binary metadata and external releases are outside this text-file scan.

Scanned **2270 text files**; found **1721 category/line matches** in **640 files**. The complete category-level list is [identifying_information.csv](results/tables/identifying_information.csv).

Re-run after staging the intended files: `python papers/order-to-role/analysis/identifying_information.py`. The command uses `git ls-files`; untracked files are not included.

## Every matching file and line

| File | Lines / filename | Matched categories |
|:--|:--|:--|
| `README.md` | 28 | Hugging Face username |
| `STUDIES.md` | 45, 49 | GitHub/local username, Hugging Face username, author name |
| `docs/PROVENANCE.md` | 5, 9–13 | GitHub/local username, author name |
| `docs/WORKFLOW.md` | 13 | GitHub/local username, author name |
| `docs/order_to_role/FREEZE.md` | 26, 104–105, 108, 110–114 | cluster name, cluster/project |
| `docs/order_to_role/FREEZE_XL.md` | 73–74, 76 | cluster name |
| `docs/order_to_role/state_2026-11-16/HANDOFF.md` | 5, 287, 303, 317, 332, 334, 338–339, 342, 349–350, 393, 397–403, 406, 408–410, 413 | GitHub/local username, author name, cluster name, cluster/project |
| `docs/order_to_role/state_2026-11-25/README.md` | 33, 48 | cluster name, cluster/project |
| `docs/order_to_role/state_2026-11-25/TODO.md` | 6 | cluster name |
| `docs/order_to_role/state_2026-11-25/result_index.md` | 164–165 | cluster name, cluster/project |
| `docs/order_to_role/state_2026-11-25/results_log.md` | 20, 36 | cluster name |
| `investigations/learning-to-bind/BRANCH_DISPOSITION.md` | 11, 13, 34, 50, 64, 75, 86, 97, 112–168, 188 | GitHub/local username, author name |
| `investigations/learning-to-bind/DEVELOPMENT.md` | 6–7 | GitHub/local username, author name |
| `investigations/learning-to-bind/EVIDENCE.md` | 19–21, 45 | GitHub/local username, author name |
| `investigations/learning-to-bind/EXPERIMENTS.md` | 20, 24–27, 37–40, 50–52, 58–59, 65–69, 75–76, 82–83, 89, 95–96 | GitHub/local username, author name |
| `investigations/learning-to-bind/INTEGRATION.md` | 11–14 | GitHub/local username, author name |
| `investigations/learning-to-bind/MECHANISMS.md` | 9–16, 20 | GitHub/local username, author name |
| `investigations/learning-to-bind/METHODS.md` | 11, 29 | GitHub/local username, author name |
| `investigations/learning-to-bind/REPRODUCE.md` | 39–40, 48 | GitHub/local username, author name |
| `investigations/learning-to-bind/RESULTS.md` | 20, 24, 37, 62, 81, 85 | GitHub/local username, author name |
| `investigations/learning-to-bind/supplementary/README.md` | 5, 11 | GitHub/local username, author name |
| `investigations/learning-to-bind/supplementary/developmental_mechanistic_evidence.md` | 3, 7, 41 | GitHub/local username, author name |
| `investigations/learning-to-bind/supplementary/extended-evidence.md` | 11–14, 21–23, 29–35, 39, 41, 45 | GitHub/local username, author name |
| `investigations/learning-to-bind/supplementary/historical-supplements.md` | 9, 13–15, 19, 23–28 | GitHub/local username, author name |
| `investigations/learning-to-bind/supplementary/mechanistic_source_notes.md` | 7, 23, 27 | GitHub/local username, author name |
| `papers/order-to-role/DEVELOPMENT.md` | 5, 24 | GitHub/local username, Hugging Face username, author name |
| `papers/order-to-role/EVIDENCE.md` | 15, 93, 153 | GitHub/local username, author name, cluster name |
| `papers/order-to-role/EXPERIMENTS.md` | 32–34, 45 | GitHub/local username, Hugging Face username, author name |
| `papers/order-to-role/INTEGRATION.md` | 22, 24, 68 | Hugging Face username, cluster name |
| `papers/order-to-role/INTERVENTIONS.md` | 20, 22, 93 | GitHub/local username, author name |
| `papers/order-to-role/LAYERS.md` | 38, 65 | GitHub/local username, author name |
| `papers/order-to-role/METHODS.md` | 5, 34, 81–83 | GitHub/local username, Hugging Face username, author name |
| `papers/order-to-role/PAPER_MAP.md` | 5 | GitHub/local username, author name |
| `papers/order-to-role/README.md` | 1, 80, 90, 115 | GitHub/local username, Hugging Face username, author name |
| `papers/order-to-role/REPRODUCE.md` | 12, 89, 93 | GitHub/local username, Hugging Face username, author name |
| `papers/order-to-role/RESULTS.md` | 10, 12, 18, 79, 105, 192 | GitHub/local username, author name |
| `papers/order-to-role/TRANSFER.md` | 47, 55, 57, 67 | GitHub/local username, Hugging Face username, author name |
| `papers/order-to-role/analysis/extra_tables.py` | 6, 15, 184 | Hugging Face username, cluster name |
| `papers/order-to-role/analysis/extractor_check/README.md` | 13 | cluster name |
| `papers/order-to-role/analysis/identifying_information.py` | 14, 16–19, 25–29 | GitHub/local username, Hugging Face username, author name, cluster name, cluster username, cluster/project, institution |
| `papers/order-to-role/archive/ARCHIVE_README.md` | 7, 21, 44 | GitHub/local username, author name, cluster name, institution |
| `papers/order-to-role/archive/COMPLETENESS.md` | 48 | cluster name |
| `papers/order-to-role/archive/README.md` | 23 | cluster name |
| `papers/order-to-role/archive/SHA256SUMS` | 452 | cluster name |
| `papers/order-to-role/archive/build_inventory.py` | 130, 171, 174 | cluster name |
| `papers/order-to-role/archive/inventory.csv` | 453 | cluster name |
| `papers/order-to-role/supplementary/S1-statistics.md` | 5 | GitHub/local username, author name |
| `papers/order-to-role/supplementary/S2-linguistic-controls.md` | 64 | GitHub/local username, author name |
| `papers/order-to-role/supplementary/S3-layerwise-and-heads.md` | 66 | GitHub/local username, author name |
| `papers/order-to-role/supplementary/S5-multilingual.md` | 9, 59 | GitHub/local username, author name |
| `papers/order-to-role/supplementary/S6-methods.md` | 10, 33, 39, 45 | GitHub/local username, author name, cluster name, institution |
| `papers/order-to-role/supplementary/historical-packages.md` | 9–13, 18 | GitHub/local username, author name |
| `results/README.md` | 9 | Hugging Face username |
| `results/slurm-otr01-7824163.out` | 53 | cluster username |
| `results/slurm-otr01-7824164.out` | 67 | cluster username |
| `results/slurm-otr01-7824360.out` | 74 | cluster username |
| `results/slurm-otr01-7824361.out` | 60 | cluster username |
| `results/slurm-otr01-7824687.out` | 240, 242, 245, 248, 251, 254 | cluster username, cluster/project |
| `results/slurm-otr01-7824787.out` | 226 | cluster username |
| `results/slurm-otr01-7826645.out` | 63 | cluster username |
| `results/slurm-otr01-7826646.out` | 72 | cluster username |
| `results/slurm-otr01-7826647.out` | 185 | cluster username |
| `results/slurm-otr01-7826987.out` | 197 | cluster username |
| `results/slurm-otr01-7828409.out` | 197 | cluster username |
| `results/slurm-otr01-7828410.out` | 36 | cluster username |
| `results/slurm-otr01-7828411.out` | 51 | cluster username |
| `results/slurm-otr01-7828412.out` | 96 | cluster username |
| `results/slurm-otr01-7828413.out` | 66 | cluster username |
| `results/slurm-otr01-7828414.out` | 160 | cluster username |
| `results/slurm-otr01-7828415.out` | 52 | cluster username |
| `results/slurm-otr01-7828416.out` | 99 | cluster username |
| `results/slurm-otr01-7828417.out` | 124 | cluster username |
| `results/slurm-otr01-7830805.out` | 162 | cluster username |
| `results/slurm-otr01-7833535.out` | 249 | cluster username |
| `results/slurm-otr01-7833537.out` | 162 | cluster username |
| `results/slurm-otr02-7824165.out` | 68–69 | cluster username |
| `results/slurm-otr02-7824193.out` | 7–8 | cluster username |
| `results/slurm-otr02-7826648.out` | 196–197 | cluster username |
| `results/slurm-otr02-7830471.out` | 127–128 | cluster username |
| `results/slurm-otr02-7830472.out` | 151–152 | cluster username |
| `results/slurm-otr02-7830473.out` | 188–189 | cluster username |
| `results/slurm-otr03-7824249.out` | 7–8 | cluster username |
| `results/slurm-otr03-7824440.out` | 7–8 | cluster username |
| `results/slurm-otr03-7826649.out` | 184–185 | cluster username |
| `results/slurm-otr03-7826821.out` | 214–215 | cluster username |
| `results/slurm-otr03-7827029.out` | 207–208 | cluster username |
| `results/slurm-otr03-7828418.out` | 67–68 | cluster username |
| `results/slurm-otr03-7828536.out` | 59–60 | cluster username |
| `results/slurm-otr03-7828538.out` | 76–77 | cluster username |
| `results/slurm-otr03-7828540.out` | 152–153 | cluster username |
| `results/slurm-otr03-7828542.out` | 104–105 | cluster username |
| `results/slurm-otr03-7828544.out` | 90–91 | cluster username |
| `results/slurm-otr03-7828546.out` | 143–144 | cluster username |
| `results/slurm-otr03-7833539.out` | 163–164 | cluster username |
| `results/slurm-otr03-7868685.out` | 7–8 | cluster username |
| `results/slurm-otr03-7877443.out` | 240, 242, 245, 248, 251, 254 | cluster username |
| `results/slurm-otr03-7878347.out` | 227–228 | cluster username |
| `results/slurm-otr03-7878354.out` | 186–187 | cluster username |
| `results/slurm-otr03-7880798.out` | 49–50 | cluster username |
| `results/slurm-otr03-7880799.out` | 148–149 | cluster username |
| `results/slurm-otr03-7885978.out` | 74–75 | cluster username |
| `results/slurm-otr03-7885979.out` | 182–183 | cluster username |
| `results/slurm-otr03-7890549.out` | 149–150 | cluster username |
| `results/slurm-otr03-7890550.out` | 144–145 | cluster username |
| `results/slurm-otr03-7911337.out` | 67–68 | cluster username |
| `results/slurm-otr03-7911338.out` | 71–72 | cluster username |
| `results/slurm-otr03-7911339.out` | 61–62 | cluster username |
| `results/slurm-otr03-7911340.out` | 75–76 | cluster username |
| `results/slurm-otr03-7911344.out` | 99–100 | cluster username |
| `results/slurm-otr03-7911345.out` | 96–97 | cluster username |
| `results/slurm-otr03-7911346.out` | 94–95 | cluster username |
| `results/slurm-otr03-7911347.out` | 59–60 | cluster username |
| `results/slurm-otr03-7911351.out` | 229–230 | cluster username |
| `results/slurm-otr03-7911352.out` | 205–206 | cluster username |
| `results/slurm-otr03-7911353.out` | 133–134 | cluster username |
| `results/slurm-otr03-7911354.out` | 153–154 | cluster username |
| `results/slurm-otr03-7911358.out` | 175–176 | cluster username |
| `results/slurm-otr03-7911359.out` | 165–166 | cluster username |
| `results/slurm-otr03-7911360.out` | 176–177 | cluster username |
| `results/slurm-otr03-7911361.out` | 186–187 | cluster username |
| `results/slurm-otr03-7911365.out` | 170–171 | cluster username |
| `results/slurm-otr03-7911366.out` | 164–165 | cluster username |
| `results/slurm-otr03-7911367.out` | 170–171 | cluster username |
| `results/slurm-otr03-7911368.out` | 135–136 | cluster username |
| `results/slurm-otr03-7944324.out` | 67–68 | cluster username |
| `results/slurm-otr03-7944325.out` | 76–77 | cluster username |
| `results/slurm-otr03-7944326.out` | 69–70 | cluster username |
| `results/slurm-otr03-7944327.out` | 81–82 | cluster username |
| `results/slurm-otr03-7944330.out` | 182–183 | cluster username |
| `results/slurm-otr03-7944331.out` | 164–165 | cluster username |
| `results/slurm-otr03-7944332.out` | 126–127 | cluster username |
| `results/slurm-otr03-7944333.out` | 118–119 | cluster username |
| `results/slurm-otr03-7944336.out` | 243–244 | cluster username |
| `results/slurm-otr03-7944337.out` | 248–249 | cluster username |
| `results/slurm-otr03-7944338.out` | 190–191 | cluster username |
| `results/slurm-otr03-7944339.out` | 197–198 | cluster username |
| `results/slurm-otr03-7944342.out` | 210–211 | cluster username |
| `results/slurm-otr03-7944343.out` | 174–175 | cluster username |
| `results/slurm-otr03-7944344.out` | 170–171 | cluster username |
| `results/slurm-otr03-7944345.out` | 176–177 | cluster username |
| `results/slurm-otr03-7944348.out` | 174–175 | cluster username |
| `results/slurm-otr03-7944349.out` | 170–171 | cluster username |
| `results/slurm-otr03-7944350.out` | 150–151 | cluster username |
| `results/slurm-otr03-7944351.out` | 174–175 | cluster username |
| `results/slurm-otr03-8028344.out` | 252–253 | cluster username |
| `results/slurm-otr03-8028345.out` | 151–152 | cluster username |
| `results/slurm-otr03-8028358.out` | 7–8 | cluster username |
| `results/slurm-otr03-8028359.out` | 39–40 | cluster username |
| `results/slurm-otr03-8028364.out` | 202–203 | cluster username |
| `results/slurm-otr03-8028365.out` | 178–179 | cluster username |
| `results/slurm-otr03-8028370.out` | 189–190 | cluster username |
| `results/slurm-otr03-8028371.out` | 155–156 | cluster username |
| `results/slurm-otr03-8028375.out` | 259–260 | cluster username |
| `results/slurm-otr03-8028376.out` | 160–161 | cluster username |
| `results/slurm-otr03-8028378.out` | 201–202 | cluster username |
| `results/slurm-otr03-8028379.out` | 178–179 | cluster username |
| `results/slurm-otr03-8028381.out` | 72–73 | cluster username |
| `results/slurm-otr03-8028385.out` | 128–129 | cluster username |
| `results/slurm-otr03-8028387.out` | 218–219 | cluster username |
| `results/slurm-otr03-8028388.out` | 198–199 | cluster username |
| `results/slurm-otr03-8046977.out` | 245–246 | cluster username |
| `results/slurm-otr03-8046978.out` | 246–247 | cluster username |
| `results/slurm-otr03-8046981.out` | 177–178 | cluster username |
| `results/slurm-otr03-8046982.out` | 192–193 | cluster username |
| `results/slurm-otr03-8046985.out` | 74–75 | cluster username |
| `results/slurm-otr03-8046986.out` | 83–84 | cluster username |
| `results/slurm-otr03-8046989.out` | 95–96 | cluster username |
| `results/slurm-otr03-8046990.out` | 159–160 | cluster username |
| `results/slurm-otr03-8046993.out` | 214–215 | cluster username |
| `results/slurm-otr03-8046994.out` | 207–208 | cluster username |
| `results/slurm-otr03-8046997.out` | 245–246 | cluster username |
| `results/slurm-otr03-8046998.out` | 227–228 | cluster username |
| `results/slurm-otr03-8047001.out` | 149–150 | cluster username |
| `results/slurm-otr03-8047002.out` | 197–198 | cluster username |
| `results/slurm-otr03-8047005.out` | 87–88 | cluster username |
| `results/slurm-otr03-8047006.out` | 47–48 | cluster username |
| `results/slurm-otr03-8047009.out` | 173–174 | cluster username |
| `results/slurm-otr03-8047010.out` | 8–9 | cluster username |
| `results/slurm-otr03-8047013.out` | 187–188 | cluster username |
| `results/slurm-otr03-8047014.out` | 119–120 | cluster username |
| `results/slurm-otr03-8055073.out` | 463–464 | cluster username |
| `results/slurm-otr03-8055074.out` | 464–465 | cluster username |
| `results/slurm-otr03-8055079.out` | 492–493 | cluster username |
| `results/slurm-otr03-8055080.out` | 463–464 | cluster username |
| `results/slurm-otr03-8074688.out` | 459–460 | cluster username |
| `results/slurm-otr03-8074689.out` | 454–455 | cluster username |
| `results/slurm-otr03-8074692.out` | 406–407 | cluster username |
| `results/slurm-otr03-8074693.out` | 382–383 | cluster username |
| `results/slurm-otr03-8074698.out` | 415–416 | cluster username |
| `results/slurm-otr03-8074699.out` | 422–423 | cluster username |
| `results/slurm-otr03-8074702.out` | 354–355 | cluster username |
| `results/slurm-otr03-8074703.out` | 472–473 | cluster username |
| `results/slurm-otr04-7828004.out` | 260–261 | cluster username |
| `results/slurm-otr04-7828005.out` | 209–210 | cluster username |
| `results/slurm-otr04-7828120.out` | 239–240 | cluster username |
| `results/slurm-otr04-7828121.out` | 252–253 | cluster username |
| `results/slurm-otr04-7828419.out` | 72–73 | cluster username |
| `results/slurm-otr04-7828537.out` | 44–45 | cluster username |
| `results/slurm-otr04-7828539.out` | 74–75 | cluster username |
| `results/slurm-otr04-7828541.out` | 141–142 | cluster username |
| `results/slurm-otr04-7828543.out` | 99–100 | cluster username |
| `results/slurm-otr04-7828545.out` | 87–88 | cluster username |
| `results/slurm-otr04-7828547.out` | 159–160 | cluster username |
| `results/slurm-otr04-7828548.out` | 248–249 | cluster username |
| `results/slurm-otr04-7833540.out` | 162–163 | cluster username |
| `results/slurm-otr05-7830612.out` | 76 | cluster username |
| `results/slurm-otr05-7830613.out` | 158 | cluster username |
| `results/slurm-otr05-7830614.out` | 128 | cluster username |
| `results/slurm-otr05-7830615.out` | 74 | cluster username |
| `results/slurm-otr05-7830616.out` | 167 | cluster username |
| `results/slurm-otr05-7830617.out` | 232 | cluster username |
| `results/slurm-otr05-7830806.out` | 164 | cluster username |
| `results/slurm-otr05-7833536.out` | 235 | cluster username |
| `results/slurm-otr05-7833538.out` | 156 | cluster username |
| `results/slurm-otr06-7847133.out` | 138, 152 | cluster username |
| `results/slurm-otr06-7847134.out` | 139, 153 | cluster username |
| `results/slurm-otr06-7847135.out` | 84, 98 | cluster username |
| `results/slurm-otr06-7847136.out` | 62, 76 | cluster username |
| `results/slurm-otr06-7847905.out` | 112, 147 | cluster username |
| `results/slurm-otr06-7847908.out` | 149, 184 | cluster username |
| `results/slurm-otr06-7848814.out` | 208, 270 | cluster username |
| `results/slurm-otr06-7848816.out` | 149, 211 | cluster username |
| `results/slurm-otr06-7850342.out` | 7, 25 | cluster username |
| `results/slurm-otr06-7850356.out` | 161, 179 | cluster username |
| `results/slurm-otr06-7859743.out` | 62, 80 | cluster username |
| `results/slurm-otr06-7859754.out` | 9, 27 | cluster username |
| `results/slurm-otr07-7865499.out` | 3 | cluster username |
| `results/slurm-otr07-7865500.out` | 3 | cluster username |
| `results/slurm-otr07-7866105.out` | 143, 154 | cluster username |
| `results/slurm-otr07-7866114.out` | 166, 168, 171, 174 | cluster username |
| `results/slurm-otr07-7867847.out` | 183, 195 | cluster username |
| `results/slurm-otr07-7911372.out` | 69, 75 | cluster username |
| `results/slurm-otr07-7911373.out` | 187, 193 | cluster username |
| `results/slurm-otr07-7911374.out` | 169, 176 | cluster username |
| `results/slurm-otr07-7944212.out` | 69, 75 | cluster username |
| `results/slurm-otr07-7944213.out` | 188, 195 | cluster username |
| `results/slurm-otr07-7944214.out` | 254, 260 | cluster username |
| `results/slurm-otr07-7944215.out` | 192, 198 | cluster username |
| `results/slurm-otr07-7944216.out` | 179, 185 | cluster username |
| `results/slurm-otr07-8028348.out` | 228, 234 | cluster username |
| `results/slurm-otr07-8028355.out` | 66, 72 | cluster username |
| `results/slurm-otr07-8028374.out` | 6, 13 | cluster username |
| `results/slurm-otr07-8055078.out` | 435, 441 | cluster username |
| `results/slurm-otr07-8055084.out` | 441, 447 | cluster username |
| `results/slurm-otr07-8074691.out` | 424, 430 | cluster username |
| `results/slurm-otr07-8074701.out` | 369, 375 | cluster username |
| `results/slurm-otr08-7867845.out` | 209, 214 | cluster username |
| `results/slurm-otr08-7867846.out` | 9, 14 | cluster username |
| `results/slurm-otr09-7877441.out` | 283, 289 | cluster username |
| `results/slurm-otr09-7877442.out` | 202, 207 | cluster username |
| `results/slurm-otr09-7878353.out` | 259, 264 | cluster username |
| `results/slurm-otr09-7885976.out` | 101, 106 | cluster username |
| `results/slurm-otr09-7885977.out` | 224, 229 | cluster username |
| `results/slurm-otr09-7890551.out` | 187, 192 | cluster username |
| `results/slurm-otr09-7911341.out` | 80, 86 | cluster username |
| `results/slurm-otr09-7911342.out` | 79, 85 | cluster username |
| `results/slurm-otr09-7911343.out` | 82, 88 | cluster username |
| `results/slurm-otr09-7911348.out` | 41, 47 | cluster username |
| `results/slurm-otr09-7911349.out` | 41, 47 | cluster username |
| `results/slurm-otr09-7911350.out` | 206, 212 | cluster username |
| `results/slurm-otr09-7911355.out` | 220, 226 | cluster username |
| `results/slurm-otr09-7911356.out` | 214, 220 | cluster username |
| `results/slurm-otr09-7911357.out` | 217, 223 | cluster username |
| `results/slurm-otr09-7911362.out` | 188, 194 | cluster username |
| `results/slurm-otr09-7911363.out` | 206, 212 | cluster username |
| `results/slurm-otr09-7911364.out` | 209, 215 | cluster username |
| `results/slurm-otr09-7911369.out` | 128, 134 | cluster username |
| `results/slurm-otr09-7911370.out` | 90, 96 | cluster username |
| `results/slurm-otr09-7911371.out` | 173, 179 | cluster username |
| `results/slurm-otr09-7944328.out` | 95, 101 | cluster username |
| `results/slurm-otr09-7944329.out` | 81, 87 | cluster username |
| `results/slurm-otr09-7944334.out` | 217, 223 | cluster username |
| `results/slurm-otr09-7944335.out` | 216, 222 | cluster username |
| `results/slurm-otr09-7944340.out` | 157, 163 | cluster username |
| `results/slurm-otr09-7944341.out` | 245, 251 | cluster username |
| `results/slurm-otr09-7944346.out` | 239, 245 | cluster username |
| `results/slurm-otr09-7944347.out` | 225, 231 | cluster username |
| `results/slurm-otr09-7944352.out` | 203, 209 | cluster username |
| `results/slurm-otr09-7944353.out` | 161, 167 | cluster username |
| `results/slurm-otr09-7947942.out` | 107, 113 | cluster username |
| `results/slurm-otr09-7947943.out` | 261, 267 | cluster username |
| `results/slurm-otr09-7947944.out` | 311, 317 | cluster username |
| `results/slurm-otr09-7947945.out` | 261, 267 | cluster username |
| `results/slurm-otr09-7947946.out` | 220, 226 | cluster username |
| `results/slurm-otr09-7957130.out` | 129, 135 | cluster username |
| `results/slurm-otr09-7957131.out` | 128, 134 | cluster username |
| `results/slurm-otr09-7957132.out` | 264, 270 | cluster username |
| `results/slurm-otr09-7957133.out` | 266, 272 | cluster username |
| `results/slurm-otr09-7957134.out` | 343, 349 | cluster username |
| `results/slurm-otr09-7957135.out` | 322, 328 | cluster username |
| `results/slurm-otr09-7957136.out` | 272, 278 | cluster username |
| `results/slurm-otr09-7957137.out` | 271, 277 | cluster username |
| `results/slurm-otr09-7957138.out` | 240, 246 | cluster username |
| `results/slurm-otr09-7957139.out` | 239, 245 | cluster username |
| `results/slurm-otr09-7986284.out` | 126, 132 | cluster username |
| `results/slurm-otr09-7986285.out` | 120, 126 | cluster username |
| `results/slurm-otr09-7986286.out` | 266, 272 | cluster username |
| `results/slurm-otr09-7986287.out` | 256, 262 | cluster username |
| `results/slurm-otr09-7986288.out` | 317, 323 | cluster username |
| `results/slurm-otr09-7986289.out` | 73, 79 | cluster username |
| `results/slurm-otr09-7986290.out` | 244, 250 | cluster username |
| `results/slurm-otr09-7986291.out` | 268, 274 | cluster username |
| `results/slurm-otr09-7986559.out` | 219, 225 | cluster username |
| `results/slurm-otr09-7986561.out` | 287, 293 | cluster username |
| `results/slurm-otr09-7986563.out` | 175, 181 | cluster username |
| `results/slurm-otr09-7986565.out` | 214, 220 | cluster username |
| `results/slurm-otr09-8028346.out` | 172 | cluster username |
| `results/slurm-otr09-8028360.out` | 57 | cluster username |
| `results/slurm-otr09-8028366.out` | 124 | cluster username |
| `results/slurm-otr09-8028372.out` | 115 | cluster username |
| `results/slurm-otr09-8028377.out` | 164 | cluster username |
| `results/slurm-otr09-8028386.out` | 86 | cluster username |
| `results/slurm-otr09-8028389.out` | 154 | cluster username |
| `results/slurm-otr09-8036068.out` | 84 | cluster username |
| `results/slurm-otr09-8036069.out` | 273 | cluster username |
| `results/slurm-otr09-8046979.out` | 225 | cluster username |
| `results/slurm-otr09-8046983.out` | 166 | cluster username |
| `results/slurm-otr09-8046987.out` | 69 | cluster username |
| `results/slurm-otr09-8046991.out` | 174 | cluster username |
| `results/slurm-otr09-8046995.out` | 174 | cluster username |
| `results/slurm-otr09-8046999.out` | 13 | cluster username |
| `results/slurm-otr09-8047003.out` | 170 | cluster username |
| `results/slurm-otr09-8047007.out` | 50 | cluster username |
| `results/slurm-otr09-8047011.out` | 167 | cluster username |
| `results/slurm-otr09-8047015.out` | 160 | cluster username |
| `results/slurm-otr09-8047633.out` | 301 | cluster username |
| `results/slurm-otr09-8047634.out` | 45 | cluster username |
| `results/slurm-otr09-8047635.out` | 184 | cluster username |
| `results/slurm-otr09-8047636.out` | 210 | cluster username |
| `results/slurm-otr09-8055071.out` | 501, 506 | cluster username |
| `results/slurm-otr09-8055072.out` | 519, 524 | cluster username |
| `results/slurm-otr09-8074685.out` | 486 | cluster username |
| `results/slurm-otr09-8074694.out` | 366 | cluster username |
| `results/slurm-otr09-8074695.out` | 467 | cluster username |
| `results/slurm-otr09-8074704.out` | 309 | cluster username |
| `results/slurm-otr10-7867805.out` | 233, 239–240 | cluster username |
| `results/slurm-otr10-7867807.out` | 177, 183–184 | cluster username |
| `results/slurm-otr10-7868025.out` | 260, 266–267 | cluster username |
| `results/slurm-otr10-7868026.out` | 21, 27–28 | cluster username |
| `results/slurm-otr11-7868023.out` | 220, 236 | cluster username |
| `results/slurm-otr11-7868024.out` | 166, 182 | cluster username |
| `results/slurm-otr12-7891706.out` | 208, 216 | cluster username |
| `results/slurm-otr12-7891707.out` | 71, 79 | cluster username |
| `results/slurm-otr12-7891708.out` | 167, 175 | cluster username |
| `results/slurm-otr12-7891709.out` | 162, 170 | cluster username |
| `results/slurm-otr12-7891710.out` | 148, 156 | cluster username |
| `results/slurm-otr13-7965320.out` | 83 | cluster username |
| `results/slurm-otr13-7965321.out` | 203 | cluster username |
| `results/slurm-otr13-7965322.out` | 269 | cluster username |
| `results/slurm-otr13-7965323.out` | 221 | cluster username |
| `results/slurm-otr13-7965324.out` | 200 | cluster username |
| `results/slurm-otr13-7968387.out` | 85 | cluster username |
| `results/slurm-otr13-7968388.out` | 84 | cluster username |
| `results/slurm-otr13-7968389.out` | 211 | cluster username |
| `results/slurm-otr13-7968390.out` | 198 | cluster username |
| `results/slurm-otr13-7968391.out` | 272 | cluster username |
| `results/slurm-otr13-7968392.out` | 20 | cluster username |
| `results/slurm-otr13-7968393.out` | 197 | cluster username |
| `results/slurm-otr13-7968394.out` | 190 | cluster username |
| `results/slurm-otr13-7968395.out` | 184 | cluster username |
| `results/slurm-otr13-7968396.out` | 120 | cluster username |
| `results/slurm-otr13-8055075.out` | 460 | cluster username |
| `results/slurm-otr13-8055081.out` | 488 | cluster username |
| `results/slurm-otr14-7986472.out` | 98, 100, 102, 104 | cluster username, cluster/project |
| `results/slurm-otr14-7986473.out` | 217 | cluster username |
| `results/slurm-otr14-7986474.out` | 267 | cluster username |
| `results/slurm-otr14-7986475.out` | 223, 225, 227, 229 | cluster username, cluster/project |
| `results/slurm-otr14-7986476.out` | 216, 218, 220, 222 | cluster username, cluster/project |
| `results/slurm-otr14-7986477.out` | 105, 107, 109, 111 | cluster username, cluster/project |
| `results/slurm-otr14-7986478.out` | 143 | cluster username |
| `results/slurm-otr14-7986479.out` | 316 | cluster username |
| `results/slurm-otr14-7986480.out` | 224, 226, 228, 230 | cluster username, cluster/project |
| `results/slurm-otr14-7986481.out` | 234, 236, 238, 240 | cluster username, cluster/project |
| `results/slurm-otr14-8028347.out` | 101 | cluster username |
| `results/slurm-otr14-8028361.out` | 56 | cluster username |
| `results/slurm-otr14-8028367.out` | 136 | cluster username |
| `results/slurm-otr14-8028373.out` | 117 | cluster username |
| `results/slurm-otr14-8063041.out` | 483, 485, 487, 489 | cluster username, cluster/project |
| `results/slurm-otr14-8063042.out` | 437, 439, 441, 443 | cluster username, cluster/project |
| `results/slurm-otr14-8074690.out` | 451 | cluster username |
| `results/slurm-otr14-8074700.out` | 403 | cluster username |
| `results/slurm-otr15-7986558.out` | 227 | cluster username |
| `results/slurm-otr15-7986560.out` | 287 | cluster username |
| `results/slurm-otr15-7986562.out` | 249 | cluster username |
| `results/slurm-otr15-7986564.out` | 199 | cluster username |
| `results/slurm-otr16-8076742.out` | 263 | cluster username |
| `results/slurm-otr16-8076743.out` | 196 | cluster username |
| `results/slurm-otr16-8076744.out` | 76 | cluster username |
| `results/slurm-otr16-8076745.out` | 211 | cluster username |
| `results/slurm-otr16-8076746.out` | 158 | cluster username |
| `results/slurm-otr16-8076747.out` | 449 | cluster username |
| `results/slurm-otr16-8076748.out` | 472 | cluster username |
| `results/slurm-otr17-8112667.out` | 192 | cluster username |
| `results/slurm-otr17-8112668.out` | 189 | cluster username |
| `results/slurm-otr17-8112669.out` | 66 | cluster username |
| `results/slurm-otr17-8112670.out` | 187 | cluster username |
| `results/slurm-otr17-8112671.out` | 190 | cluster username |
| `results/slurm-otr17-8112672.out` | 424 | cluster username |
| `results/slurm-otr17-8112673.out` | 424 | cluster username |
| `results/slurm-otr18-8221915.out` | 231–233, 236 | cluster username, cluster/project |
| `results/slurm-otr18-8221916.out` | 161 | cluster username |
| `results/slurm-otr18-8221917.out` | 75 | cluster username |
| `results/slurm-otr18-8221918.out` | 184 | cluster username |
| `results/slurm-otr18-8221919.out` | 180 | cluster username |
| `results/slurm-otr18-8221920.out` | 4 | cluster username |
| `results/slurm-otr18-8221922.out` | 4 | cluster username |
| `results/slurm-otr18-8223245.out` | 207 | cluster username |
| `results/slurm-otr18-8223246.out` | 457 | cluster username |
| `results/slurm-otr18-8223247.out` | 472 | cluster username |
| `results/slurm-otr18-8224607.out` | 224 | cluster username |
| `results/slurm-otr18-8224608.out` | 176 | cluster username |
| `results/slurm-otr18-8224609.out` | 65 | cluster username |
| `results/slurm-otr18-8224610.out` | 204 | cluster username |
| `results/slurm-otr18-8224611.out` | 180 | cluster username |
| `results/slurm-otr18-8224612.out` | 475 | cluster username |
| `results/slurm-otr18-8224613.out` | 465 | cluster username |
| `results/slurm-otrbat-7865497.out` | 211, 244, 265, 286, 307, 328, 349, 369 | cluster username |
| `results/slurm-otrbat-7865498.out` | 154, 187, 208, 229, 250, 271, 292, 312 | cluster username |
| `results/slurm-otrbat-7880794.out` | 84, 117, 138, 159, 180, 201, 222, 242 | cluster username |
| `results/slurm-otrbat-7880795.out` | 199, 232, 253, 274, 295, 316, 337, 357 | cluster username |
| `results/slurm-otrbat-7880796.out` | 192, 225, 246, 267, 288, 309, 330, 350 | cluster username |
| `results/slurm-otrbat-7885980.out` | 58, 90 | cluster username |
| `results/slurm-otrbat-7885981.out` | 185, 217 | cluster username |
| `results/slurm-otrbat-7890344.out` | 57, 90, 111, 132, 153, 174, 195, 215 | cluster username |
| `results/slurm-otrbat-7890345.out` | 177, 210, 231, 252, 273, 294, 315, 335 | cluster username |
| `results/slurm-otrgen-7845667.out` | 205 | cluster username |
| `results/slurm-otrgen-7847126.out` | 226 | cluster username |
| `results/slurm-otrgen-7847127.out` | 156 | cluster username |
| `results/slurm-otrgen-7847128.out` | 183 | cluster username |
| `results/slurm-otrgen-7847129.out` | 222 | cluster username |
| `results/slurm-otrgen-7847130.out` | 7 | cluster username |
| `results/slurm-otrgen-7847131.out` | 148 | cluster username |
| `results/slurm-otrgen-7847132.out` | 101 | cluster username |
| `results/slurm-otrgen-7847903.out` | 105 | cluster username |
| `results/slurm-otrgen-7847904.out` | 96 | cluster username |
| `results/slurm-otrgen-7847906.out` | 36 | cluster username |
| `results/slurm-otrgen-7847907.out` | 166 | cluster username |
| `results/slurm-otrgen-7848813.out` | 214 | cluster username |
| `results/slurm-otrgen-7848815.out` | 154 | cluster username |
| `results/slurm-otrgen-7850331.out` | 197 | cluster username |
| `results/slurm-otrgen-7850332.out` | 222 | cluster username |
| `results/slurm-otrgen-7850333.out` | 225 | cluster username |
| `results/slurm-otrgen-7850334.out` | 160 | cluster username |
| `results/slurm-otrgen-7850335.out` | 129 | cluster username |
| `results/slurm-otrgen-7850336.out` | 7 | cluster username |
| `results/slurm-otrgen-7850337.out` | 137 | cluster username |
| `results/slurm-otrgen-7850338.out` | 29 | cluster username |
| `results/slurm-otrgen-7850339.out` | 38 | cluster username |
| `results/slurm-otrgen-7850340.out` | 7 | cluster username |
| `results/slurm-otrgen-7850341.out` | 124 | cluster username |
| `results/slurm-otrgen-7850343.out` | 165 | cluster username |
| `results/slurm-otrgen-7850346.out` | 10 | cluster username |
| `results/slurm-otrgen-7850347.out` | 94 | cluster username |
| `results/slurm-otrgen-7850348.out` | 63 | cluster username |
| `results/slurm-otrgen-7850349.out` | 23 | cluster username |
| `results/slurm-otrgen-7850350.out` | 10 | cluster username |
| `results/slurm-otrgen-7850351.out` | 10 | cluster username |
| `results/slurm-otrgen-7850352.out` | 10 | cluster username |
| `results/slurm-otrgen-7850353.out` | 10 | cluster username |
| `results/slurm-otrgen-7850354.out` | 163 | cluster username |
| `results/slurm-otrgen-7850355.out` | 145 | cluster username |
| `results/slurm-otrgen-7859733.out` | 201 | cluster username |
| `results/slurm-otrgen-7859734.out` | 191 | cluster username |
| `results/slurm-otrgen-7859735.out` | 197 | cluster username |
| `results/slurm-otrgen-7859736.out` | 200 | cluster username |
| `results/slurm-otrgen-7859737.out` | 131 | cluster username |
| `results/slurm-otrgen-7859738.out` | 128 | cluster username |
| `results/slurm-otrgen-7859739.out` | 129 | cluster username |
| `results/slurm-otrgen-7859740.out` | 100 | cluster username |
| `results/slurm-otrgen-7859741.out` | 53 | cluster username |
| `results/slurm-otrgen-7859742.out` | 59 | cluster username |
| `results/slurm-otrgen-7859744.out` | 159 | cluster username |
| `results/slurm-otrgen-7859745.out` | 164 | cluster username |
| `results/slurm-otrgen-7859746.out` | 117 | cluster username |
| `results/slurm-otrgen-7859747.out` | 111 | cluster username |
| `results/slurm-otrgen-7859748.out` | 113 | cluster username |
| `results/slurm-otrgen-7859749.out` | 85 | cluster username |
| `results/slurm-otrgen-7859750.out` | 21 | cluster username |
| `results/slurm-otrgen-7859751.out` | 50 | cluster username |
| `results/slurm-otrgen-7859752.out` | 22 | cluster username |
| `results/slurm-otrgen-7859753.out` | 23 | cluster username |
| `results/slurm-otrgen-7866107.out` | 158 | cluster username |
| `results/slurm-otrgen-7866108.out` | 123 | cluster username |
| `results/slurm-otrgen-7866109.out` | 119 | cluster username |
| `results/slurm-otrgen-7866110.out` | 163 | cluster username |
| `results/slurm-otrgen-7866111.out` | 162 | cluster username |
| `results/slurm-otrgen-7866112.out` | 71 | cluster username |
| `results/slurm-otrgen-7866113.out` | 38 | cluster username |
| `results/slurm-otrgen-7866116.out` | 102 | cluster username |
| `results/slurm-otrgen-7866117.out` | 134 | cluster username |
| `results/slurm-otrgen-7866118.out` | 70 | cluster username |
| `results/slurm-otrgen-7866119.out` | 113 | cluster username |
| `results/slurm-otrgen-7866120.out` | 139 | cluster username |
| `results/slurm-otrgen-7866121.out` | 82 | cluster username |
| `results/slurm-otrgen-7866122.out` | 107 | cluster username |
| `results/slurm-otrgen-7892902.out` | 6 | cluster username |
| `results/slurm-otrgen-7892903.out` | 6 | cluster username |
| `results/slurm-otrgen-7892904.out` | 6 | cluster username |
| `results/slurm-otrgen-7892905.out` | 6 | cluster username |
| `results/slurm-otrgen-7892906.out` | 173 | cluster username |
| `results/slurm-otrgen-7892907.out` | 158 | cluster username |
| `results/slurm-otrgen-7892908.out` | 6 | cluster username |
| `results/slurm-otrgen-7892909.out` | 129 | cluster username |
| `results/slurm-otrgen-7892915.out` | 238 | cluster username |
| `results/slurm-otrgen-7892916.out` | 7 | cluster username |
| `results/slurm-otrgen-7892917.out` | 7 | cluster username |
| `results/slurm-otrgen-7892918.out` | 216 | cluster username |
| `results/slurm-otrgen-7892919.out` | 74 | cluster username |
| `results/slurm-otrgen-7892920.out` | 60 | cluster username |
| `results/slurm-otrgen-7892921.out` | 30 | cluster username |
| `results/slurm-otrgen-7892922.out` | 12 | cluster username |
| `results/slurm-otrgen-7892923.out` | 6 | cluster username |
| `results/slurm-otrgen-7892924.out` | 6 | cluster username |
| `results/slurm-otrgen-7892925.out` | 6 | cluster username |
| `results/slurm-otrgen-7892926.out` | 6 | cluster username |
| `results/slurm-otrgen-7895624.out` | 183 | cluster username |
| `results/slurm-otrgen-7895625.out` | 139 | cluster username |
| `results/slurm-otrgen-7895626.out` | 156 | cluster username |
| `results/slurm-otrgen-7895627.out` | 130 | cluster username |
| `results/slurm-otrgen-7895628.out` | 147 | cluster username |
| `results/slurm-otrgen-7895629.out` | 67 | cluster username |
| `results/slurm-otrgen-7895630.out` | 78 | cluster username |
| `results/slurm-otrgen-7895631.out` | 43 | cluster username |
| `results/slurm-otrgen-7895632.out` | 16 | cluster username |
| `results/slurm-otrgen-7895633.out` | 36 | cluster username |
| `results/slurm-otrgen-7895634.out` | 6 | cluster username |
| `results/slurm-otrgen-7895635.out` | 6 | cluster username |
| `results/slurm-otrgen-7895636.out` | 191 | cluster username |
| `results/slurm-otrgen-7895637.out` | 6 | cluster username |
| `results/slurm-otrgen-7895638.out` | 7 | cluster username |
| `results/slurm-otrgen-7895639.out` | 6 | cluster username |
| `results/slurm-otrgen-7895640.out` | 6 | cluster username |
| `results/slurm-otrgen-7895641.out` | 6 | cluster username |
| `results/slurm-otrgen-7895642.out` | 182 | cluster username |
| `results/slurm-otrgen-7895643.out` | 144 | cluster username |
| `results/slurm-otrgen-7895644.out` | 15 | cluster username |
| `results/slurm-otrgen-7895645.out` | 128 | cluster username |
| `results/slurm-otrgen-7895646.out` | 73 | cluster username |
| `results/slurm-otrgen-7895647.out` | 23 | cluster username |
| `results/slurm-otrgen-7895648.out` | 191 | cluster username |
| `results/slurm-otrgen-7895649.out` | 118 | cluster username |
| `results/slurm-otrgen-7895650.out` | 123 | cluster username |
| `results/slurm-otrgen-7895651.out` | 102 | cluster username |
| `results/slurm-otrgen-7895652.out` | 23 | cluster username |
| `results/slurm-otrgen-7895653.out` | 88 | cluster username |
| `results/slurm-otrgen-7905903.out` | 162 | cluster username |
| `results/slurm-otrgen-7905904.out` | 160 | cluster username |
| `results/slurm-otrgen-7905905.out` | 162 | cluster username |
| `results/slurm-otrgen-7905906.out` | 158 | cluster username |
| `results/slurm-otrgen-7905907.out` | 193 | cluster username |
| `results/slurm-otrgen-7905908.out` | 179 | cluster username |
| `results/slurm-otrgen-7905909.out` | 187 | cluster username |
| `results/slurm-otrgen-7905910.out` | 185 | cluster username |
| `results/slurm-otrgen-7905911.out` | 108 | cluster username |
| `results/slurm-otrgen-7905912.out` | 100 | cluster username |
| `results/slurm-otrgen-7905913.out` | 112 | cluster username |
| `results/slurm-otrgen-7905914.out` | 108 | cluster username |
| `results/slurm-otrgen-8028342.out` | 242 | cluster username |
| `results/slurm-otrgen-8028343.out` | 223 | cluster username |
| `results/slurm-otrgen-8028349.out` | 196 | cluster username |
| `results/slurm-otrgen-8028350.out` | 114 | cluster username |
| `results/slurm-otrgen-8028356.out` | 75 | cluster username |
| `results/slurm-otrgen-8028357.out` | 80 | cluster username |
| `results/slurm-otrgen-8028362.out` | 219 | cluster username |
| `results/slurm-otrgen-8028363.out` | 10 | cluster username |
| `results/slurm-otrgen-8028368.out` | 208 | cluster username |
| `results/slurm-otrgen-8028369.out` | 113 | cluster username |
| `results/slurm-otrgen-8046976.out` | 242 | cluster username |
| `results/slurm-otrgen-8046980.out` | 197 | cluster username |
| `results/slurm-otrgen-8046984.out` | 73 | cluster username |
| `results/slurm-otrgen-8046988.out` | 201 | cluster username |
| `results/slurm-otrgen-8046992.out` | 194 | cluster username |
| `results/slurm-otrgen-8046996.out` | 249 | cluster username |
| `results/slurm-otrgen-8047000.out` | 184 | cluster username |
| `results/slurm-otrgen-8047004.out` | 86 | cluster username |
| `results/slurm-otrgen-8047008.out` | 222 | cluster username |
| `results/slurm-otrgen-8047012.out` | 211 | cluster username |
| `results/slurm-otrgen-8055076.out` | 469 | cluster username |
| `results/slurm-otrgen-8055077.out` | 453 | cluster username |
| `results/slurm-otrgen-8055082.out` | 482 | cluster username |
| `results/slurm-otrgen-8055083.out` | 453 | cluster username |
| `results/slurm-otrgen-8074686.out` | 463 | cluster username |
| `results/slurm-otrgen-8074687.out` | 442 | cluster username |
| `results/slurm-otrgen-8074696.out` | 461 | cluster username |
| `results/slurm-otrgen-8074697.out` | 466 | cluster username |
| `results/slurm-otrq-7997132.out` | 7, 226, 436, 633, 836, 1023, 1263, 1494, 1722 | cluster username |
| `results/slurm-otrq-7997133.out` | 64, 111, 155, 203, 248, 288, 333, 411, 470 | cluster username |
| `results/slurm-otrq-7997134.out` | 216, 431, 631, 831, 1014, 1218, 1397, 1575, 1744 | cluster username |
| `results/slurm-otrq-7997135.out` | 194, 391, 573, 737, 911, 1079, 1250, 1435, 1612 | cluster username |
| `results/slurm-otrq-7997136.out` | 222, 416, 611, 787, 967, 1135, 1314, 1476, 1636 | cluster username |
| `results/slurm-wikidl-7949955.out` | 19 | cluster/project |
| `results/slurm-wikiroles-7950828.out` | 391, 393, 395 | cluster username |
| `results/test0_attempts_pelle.md` | PATH | cluster name |
| `results/wiki_roles_en.summary.json` | 5–12 | cluster/project |
| `results/wiki_roles_v2_en.summary.json` | 5–20 | cluster/project |
| `scripts/slurm/otr01_pelle.sbatch` | PATH; 2, 5–7, 9, 12, 21 | cluster name, cluster/project |
| `scripts/slurm/otr02_pelle.sbatch` | PATH; 2, 5–7, 9, 12, 21 | cluster name, cluster/project |
| `scripts/slurm/otr03_pelle.sbatch` | PATH; 2, 5–7, 9, 12, 21 | cluster name, cluster/project |
| `scripts/slurm/otr04_pelle.sbatch` | PATH; 2, 5, 7, 10, 19 | cluster name, cluster/project |
| `scripts/slurm/otr05_pelle.sbatch` | PATH; 2, 5–7, 9, 12, 21 | cluster name, cluster/project |
| `scripts/slurm/otr06_pelle.sbatch` | PATH; 2, 5–7, 9, 12, 21 | cluster name, cluster/project |
| `scripts/slurm/otr07_pelle.sbatch` | PATH; 2, 5–7, 9, 12, 21 | cluster name, cluster/project |
| `scripts/slurm/otr08_pelle.sbatch` | PATH; 2, 5–7, 9, 12, 21 | cluster name, cluster/project |
| `scripts/slurm/otr09_pelle.sbatch` | PATH; 2, 5–6, 15 | cluster name, cluster/project |
| `scripts/slurm/otr10_pelle.sbatch` | PATH; 2, 5–6, 17 | cluster name, cluster/project |
| `scripts/slurm/otr11_pelle.sbatch` | PATH; 2, 5–6, 15 | cluster name, cluster/project |
| `scripts/slurm/otr12_pelle.sbatch` | PATH; 2, 5, 14 | cluster name, cluster/project |
| `scripts/slurm/otr13_pelle.sbatch` | PATH; 2, 5–6, 15 | cluster name, cluster/project |
| `scripts/slurm/otr14_pelle.sbatch` | PATH; 2, 5–6, 15 | cluster name, cluster/project |
| `scripts/slurm/otr15_pelle.sbatch` | PATH; 2, 5–6, 15 | cluster name, cluster/project |
| `scripts/slurm/otr16_dev_submit.sh` | 8, 27 | cluster name, cluster/project |
| `scripts/slurm/otr16_pelle.sbatch` | PATH; 2, 13 | cluster name, cluster/project |
| `scripts/slurm/otr17_dev_submit.sh` | 9, 27 | cluster name, cluster/project |
| `scripts/slurm/otr17_pelle.sbatch` | PATH; 2, 11 | cluster name, cluster/project |
| `scripts/slurm/otr18_dev_submit.sh` | 10, 28 | cluster name, cluster/project |
| `scripts/slurm/otr18_pelle.sbatch` | PATH; 2, 11 | cluster name, cluster/project |
| `scripts/slurm/otr18ml_dev_submit.sh` | 9, 27 | cluster name, cluster/project |
| `scripts/slurm/otr19_pelle.sbatch` | PATH; 2, 12 | cluster name, cluster/project |
| `scripts/slurm/otr19_submit.sh` | 3, 10, 47 | cluster name, cluster/project |
| `scripts/slurm/otr20_pelle.sbatch` | PATH; 2, 12 | cluster name, cluster/project |
| `scripts/slurm/otr20_submit.sh` | 3, 9, 32 | cluster name, cluster/project |
| `scripts/slurm/otr_70b_test0_submit.sh` | 2, 10, 47–53, 55–57 | cluster name, cluster/project |
| `scripts/slurm/otr_battery_pelle.sbatch` | PATH; 2, 5–7, 9, 12, 21 | cluster name, cluster/project |
| `scripts/slurm/otr_big_dev_submit.sh` | 12, 31, 35–40 | cluster name, cluster/project |
| `scripts/slurm/otr_big_smoke.sbatch` | 4–5 | cluster/project |
| `scripts/slurm/otr_download.sbatch` | 3–4, 9–10 | cluster/project |
| `scripts/slurm/otr_fullsentence_test0_submit.sh` | 2, 10, 42 | cluster name, cluster/project |
| `scripts/slurm/otr_sp_battery_dev_submit.sh` | 3, 10, 39 | cluster name, cluster/project |
| `scripts/slurm/otr_test0_submit.sh` | 2, 9, 45–50, 52, 62–64 | cluster name, cluster/project |
| `scripts/slurm/otr_xl_test0_submit.sh` | 2, 10, 55–58 | cluster name, cluster/project |
| `scripts/slurm/otrgen_pelle.sbatch` | PATH; 2, 5–7, 9, 12, 21 | cluster name, cluster/project |
| `scripts/slurm/otrq_battery_pelle.sbatch` | PATH; 9, 11 | cluster name |
| `scripts/slurm/setup_pelle.sh` | PATH; 2, 5–6, 15, 78–80 | cluster name, cluster/project |
| `scripts/slurm/wiki_extract_pelle.sbatch` | PATH; 4 | cluster name, cluster/project |
| `scripts/wiki_download.sh` | 4 | cluster/project |
| `scripts/wiki_extract_roles.py` | 30 | cluster name |
| `src/relational_lab/experiments/THIRD_PARTY_DATA.md` | 18 | Hugging Face username |
| `src/relational_lab/experiments/multilingual_stimuli.py` | 3 | author name |
| `supplementary/research-resources.md` | 11, 17–23, 27, 33, 39–45, 47, 51, 53 | GitHub/local username, author name |
| `tests/test_device_map.py` | 5, 46 | cluster name |

## Files excluded from the text scan

These binary/non-UTF-8 files need a separate metadata and rendered-content check before an anonymous release. Exclusion is not a finding that they are anonymous.

- `docs/order_to_role/figures/cross_model_otr.png`
- `docs/order_to_role/figures/layer_question_side.png`
- `docs/order_to_role/figures/layer_role_code.png`
- `docs/order_to_role/figures/question_binding_depth.png`
- `docs/order_to_role/review_2026-11/figures/f1_forced_choice_vs_generation.png`
- `docs/order_to_role/review_2026-11/figures/f2_stranded_by_question.png`
- `docs/order_to_role/review_2026-11/figures/f3_within_item_formats.png`
- `docs/order_to_role/review_2026-11/figures/f4_logit_lens.png`
- `docs/order_to_role/review_2026-11/figures/f5_stranded_p_frames.png`
- `docs/order_to_role/review_2026-11/figures/f6_passive_agent_by_verb.png`
- `docs/order_to_role/review_2026-11/figures/f7_question_variants_by_format.png`
- `docs/order_to_role/review_2026-11/figures/legacy_cross_model_otr.png`
- `docs/order_to_role/review_2026-11/figures/legacy_layer_question_side.png`
- `docs/order_to_role/review_2026-11/figures/legacy_layer_role_code.png`
- `docs/order_to_role/review_2026-11/figures/legacy_question_binding_depth.png`
- `papers/order-to-role/results/figures/fig10_otr17_role_direction.pdf`
- `papers/order-to-role/results/figures/fig11_otr18_edit_sizes.pdf`
- `papers/order-to-role/results/figures/fig11_otr18_geometry_Gemma.pdf`
- `papers/order-to-role/results/figures/fig11_otr18_geometry_Granite.pdf`
- `papers/order-to-role/results/figures/fig11_otr18_geometry_Llama_70B.pdf`
- `papers/order-to-role/results/figures/fig11_otr18_geometry_OLMo.pdf`
- `papers/order-to-role/results/figures/fig11_otr18_geometry_Qwen2.5_72B.pdf`
- `papers/order-to-role/results/figures/fig11_otr18_geometry_Qwen3.8.pdf`
- `papers/order-to-role/results/figures/fig11_otr18_geometry_phi-4.pdf`
- `papers/order-to-role/results/figures/fig12_otr18_progression_Gemma.pdf`
- `papers/order-to-role/results/figures/fig12_otr18_progression_Granite.pdf`
- `papers/order-to-role/results/figures/fig12_otr18_progression_Llama_70B.pdf`
- `papers/order-to-role/results/figures/fig12_otr18_progression_OLMo.pdf`
- `papers/order-to-role/results/figures/fig12_otr18_progression_Qwen2.5_72B.pdf`
- `papers/order-to-role/results/figures/fig12_otr18_progression_Qwen3.8.pdf`
- `papers/order-to-role/results/figures/fig12_otr18_progression_phi-4.pdf`
- `papers/order-to-role/results/figures/fig12_otr18_progression_summary.pdf`
- `papers/order-to-role/results/figures/fig13_otr18_compass_Gemma.pdf`
- `papers/order-to-role/results/figures/fig13_otr18_compass_all.pdf`
- `papers/order-to-role/results/figures/fig14_fullsentence.pdf`
- `papers/order-to-role/results/figures/fig15_sp_battery.pdf`
- `papers/order-to-role/results/figures/fig16_otr20_attention.pdf`
- `papers/order-to-role/results/figures/paper/fig0_schematic.pdf`
- `papers/order-to-role/results/figures/paper/fig1b_failing_question_test0.pdf`
- `papers/order-to-role/results/figures/paper/fig2b_role_code_by_layer.pdf`
- `papers/order-to-role/results/figures/paper/fig3b_question_to_answer.pdf`
- `papers/order-to-role/results/figures/paper/fig4b_layer_order.pdf`
- `papers/order-to-role/results/figures/paper/fig7_heldout_forest.pdf`
- `papers/order-to-role/results/figures/paper/fig8_head_repair.pdf`
- `reports/ml086/calibration_bases.pt`
- `reports/ml088/calibration_probes.pt`
- `results/ml037_scratch_seed17.pt`
- `results/ml037_scratch_seed7.pt`
- `results/ml041_scratch_seed101.pt`
- `results/ml041_scratch_seed103.pt`
- `results/ml041_scratch_seed107.pt`
- `results/ml041_scratch_seed109.pt`
- `results/ml041_scratch_seed113.pt`
- `results/ml041_scratch_seed127.pt`
- `results/ml046_en_seed201.pt`
- `results/ml046_en_seed211.pt`
- `results/ml046_en_seed223.pt`
- `results/ml046_en_seed227.pt`
- `results/ml046_es_seed201.pt`
- `results/ml046_es_seed211.pt`
- `results/ml046_es_seed223.pt`
- `results/ml046_es_seed227.pt`
- `results/ml047_es_seed301.pt`
- `results/ml047_es_seed307.pt`
- `results/ml047_es_seed311.pt`
- `results/ml047_es_seed313.pt`
- `results/otr02_Qwen__Qwen2.5-1.5B_dev_20261113T204310.png`
- `results/otr02_Qwen__Qwen2.5-14B-Instruct_dev_20261115T121506.png`
- `results/otr02_Qwen__Qwen2.5-7B_dev_20261113T204238.png`
- `results/otr02_allenai__OLMo-2-0325-32B-Instruct_dev_20261115T122134.png`
- `results/otr02_allenai__OLMo-2-1124-13B-Instruct_dev_20261115T120304.png`
- `results/otr02_google__gemma-4-31B-it_dev_20261114T130655.png`
- `results/otr03_Qwen__Qwen2.5-1.5B-Instruct_dev_20261114T234448.png`
- `results/otr03_Qwen__Qwen2.5-14B-Instruct_dev_20261115T011236.png`
- `results/otr03_Qwen__Qwen2.5-32B-Instruct_dev_20261114T182808.png`
- `results/otr03_Qwen__Qwen2.5-72B-Instruct_dev_20261128T061954.png`
- `results/otr03_Qwen__Qwen2.5-72B-Instruct_dev_aq_20261128T073322.png`
- `results/otr03_Qwen__Qwen2.5-72B-Instruct_test0_20261128T184529.png`
- `results/otr03_Qwen__Qwen2.5-72B-Instruct_test0_aq_20261128T190810.png`
- `results/otr03_Qwen__Qwen2.5-72B-Instruct_test0_bx-transitive_20261128T195618.png`
- `results/otr03_Qwen__Qwen2.5-72B-Instruct_test0_bx-transitive_aq_20261128T200710.png`
- `results/otr03_Qwen__Qwen2.5-7B-Instruct_dev_20261115T000258.png`
- `results/otr03_Qwen__Qwen2.5-7B_dev_20261113T210111.png`
- `results/otr03_Qwen__Qwen2.5-7B_dev_20261113T213122.png`
- `results/otr03_Qwen__Qwen2.5-7B_dev_20261114T233555.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_20261116T013154.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_aq_20261118T201839.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_bx-psych_20261120T173059.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_bx-psych_aq_20261120T175417.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_bx-transitive_20261120T172610.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_bx-transitive_aq_20261120T173909.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_es_20261121T181514.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_es_20261121T181746.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_gl_20261121T182909.png`
- `results/otr03_Qwen__Qwen3.8-27B_dev_gl_20261121T185441.png`
- `results/otr03_Qwen__Qwen3.8-27B_test0_20261126T121641.png`
- `results/otr03_Qwen__Qwen3.8-27B_test0_aq_20261126T122519.png`
- `results/otr03_Qwen__Qwen3.8-27B_test0_bx-transitive_20261126T140916.png`
- `results/otr03_Qwen__Qwen3.8-27B_test0_bx-transitive_aq_20261126T141437.png`
- `results/otr03_Qwen__Qwen3.8-27B_test0_es_20261126T195419.png`
- `results/otr03_Qwen__Qwen3.8-27B_test0_es_20261126T195825.png`
- `results/otr03_Qwen__Qwen3.8-27B_test0_gl_20261126T213832.png`
- `results/otr03_Qwen__Qwen3.8-27B_test0_gl_20261126T214430.png`
- `results/otr03_allenai__OLMo-2-0325-32B-Instruct_dev_20261115T013059.png`
- `results/otr03_allenai__OLMo-2-1124-13B-Instruct_dev_20261115T005114.png`
- `results/otr03_allenai__OLMo-2-1124-7B-Instruct_dev_20261114T235848.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_20261119T021052.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_aq_20261119T122830.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_bx-psych_20261120T161753.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_bx-psych_aq_20261120T164112.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_bx-transitive_20261120T161315.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_bx-transitive_aq_20261120T163016.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_es_20261121T162957.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_es_20261121T171426.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_gl_20261121T165126.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_dev_gl_20261121T175237.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_test0_20261126T131310.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_test0_aq_20261126T131716.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_test0_bx-transitive_20261126T143213.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_test0_bx-transitive_aq_20261126T143525.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_test0_es_20261126T203139.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_test0_es_20261126T203257.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_test0_gl_20261126T221451.png`
- `results/otr03_allenai__Olmo-3.1-32B-Instruct_test0_gl_20261126T221931.png`
- `results/otr03_google__gemma-4-31B-it_dev_20261114T132626.png`
- `results/otr03_google__gemma-4-31B-it_dev_20261114T151524.png`
- `results/otr03_google__gemma-4-31B-it_dev_20261118T015021.png`
- `results/otr03_google__gemma-4-31B-it_dev_aq_20261118T194929.png`
- `results/otr03_google__gemma-4-31B-it_dev_bx-psych_20261120T144643.png`
- `results/otr03_google__gemma-4-31B-it_dev_bx-psych_aq_20261120T151715.png`
- `results/otr03_google__gemma-4-31B-it_dev_bx-transitive_20261120T144145.png`
- `results/otr03_google__gemma-4-31B-it_dev_bx-transitive_aq_20261120T144333.png`
- `results/otr03_google__gemma-4-31B-it_dev_es_20261121T150529.png`
- `results/otr03_google__gemma-4-31B-it_dev_es_20261121T152510.png`
- `results/otr03_google__gemma-4-31B-it_dev_gl_20261121T152637.png`
- `results/otr03_google__gemma-4-31B-it_dev_gl_20261121T154300.png`
- `results/otr03_google__gemma-4-31B-it_test0_20261126T112318.png`
- `results/otr03_google__gemma-4-31B-it_test0_aq_20261126T114235.png`
- `results/otr03_google__gemma-4-31B-it_test0_bx-transitive_20261126T140428.png`
- `results/otr03_google__gemma-4-31B-it_test0_bx-transitive_aq_20261126T140209.png`
- `results/otr03_google__gemma-4-31B-it_test0_es_20261126T193515.png`
- `results/otr03_google__gemma-4-31B-it_test0_es_20261126T193855.png`
- `results/otr03_google__gemma-4-31B-it_test0_gl_20261126T211435.png`
- `results/otr03_google__gemma-4-31B-it_test0_gl_20261126T212647.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_20261119T153725.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_aq_20261119T151027.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_bx-psych_20261120T133438.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_bx-psych_aq_20261120T134043.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_bx-transitive_20261120T132446.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_bx-transitive_aq_20261120T134157.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_es_20261121T134939.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_es_20261121T135618.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_gl_20261121T135832.png`
- `results/otr03_ibm-granite__granite-4.2-30b_dev_gl_20261121T140425.png`
- `results/otr03_ibm-granite__granite-4.2-30b_test0_20261126T133357.png`
- `results/otr03_ibm-granite__granite-4.2-30b_test0_aq_20261126T134633.png`
- `results/otr03_ibm-granite__granite-4.2-30b_test0_bx-transitive_20261126T144716.png`
- `results/otr03_ibm-granite__granite-4.2-30b_test0_bx-transitive_aq_20261126T144624.png`
- `results/otr03_ibm-granite__granite-4.2-30b_test0_es_20261126T204904.png`
- `results/otr03_ibm-granite__granite-4.2-30b_test0_es_20261126T205130.png`
- `results/otr03_ibm-granite__granite-4.2-30b_test0_gl_20261126T222929.png`
- `results/otr03_ibm-granite__granite-4.2-30b_test0_gl_20261126T223255.png`
- `results/otr03_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T142356.png`
- `results/otr03_meta-llama__Llama-3.3-70B-Instruct_dev_aq_20261127T133736.png`
- `results/otr03_meta-llama__Llama-3.3-70B-Instruct_test0_20261128T135644.png`
- `results/otr03_meta-llama__Llama-3.3-70B-Instruct_test0_aq_20261128T152046.png`
- `results/otr03_meta-llama__Llama-3.3-70B-Instruct_test0_bx-transitive_20261128T161446.png`
- `results/otr03_meta-llama__Llama-3.3-70B-Instruct_test0_bx-transitive_aq_20261128T163022.png`
- `results/otr03_microsoft__phi-4_dev_20261118T221350.png`
- `results/otr03_microsoft__phi-4_dev_aq_20261119T100432.png`
- `results/otr03_microsoft__phi-4_dev_bx-psych_20261120T125436.png`
- `results/otr03_microsoft__phi-4_dev_bx-psych_aq_20261120T125849.png`
- `results/otr03_microsoft__phi-4_dev_bx-transitive_20261120T125608.png`
- `results/otr03_microsoft__phi-4_dev_bx-transitive_aq_20261120T125731.png`
- `results/otr03_microsoft__phi-4_dev_es_20261121T130350.png`
- `results/otr03_microsoft__phi-4_dev_es_20261121T131011.png`
- `results/otr03_microsoft__phi-4_dev_gl_20261121T130701.png`
- `results/otr03_microsoft__phi-4_dev_gl_20261121T131339.png`
- `results/otr03_microsoft__phi-4_test0_20261126T123500.png`
- `results/otr03_microsoft__phi-4_test0_aq_20261126T124001.png`
- `results/otr03_microsoft__phi-4_test0_bx-transitive_20261126T141717.png`
- `results/otr03_microsoft__phi-4_test0_bx-transitive_aq_20261126T142351.png`
- `results/otr03_microsoft__phi-4_test0_es_20261126T200557.png`
- `results/otr03_microsoft__phi-4_test0_es_20261126T200818.png`
- `results/otr03_microsoft__phi-4_test0_gl_20261126T214746.png`
- `results/otr03_microsoft__phi-4_test0_gl_20261126T215246.png`
- `results/otr04_Qwen__Qwen2.5-1.5B-Instruct_dev_20261114T233743.png`
- `results/otr04_Qwen__Qwen2.5-14B-Instruct_dev_20261115T012803.png`
- `results/otr04_Qwen__Qwen2.5-32B-Instruct_dev_20261114T192737.png`
- `results/otr04_Qwen__Qwen2.5-32B-Instruct_dev_20261114T223500.png`
- `results/otr04_Qwen__Qwen2.5-7B-Instruct_dev_20261115T000203.png`
- `results/otr04_Qwen__Qwen2.5-7B_dev_20261114T232608.png`
- `results/otr04_Qwen__Qwen3.8-27B_dev_20261116T024148.png`
- `results/otr04_allenai__OLMo-2-0325-32B-Instruct_dev_20261115T012520.png`
- `results/otr04_allenai__OLMo-2-1124-13B-Instruct_dev_20261115T003813.png`
- `results/otr04_allenai__OLMo-2-1124-7B-Instruct_dev_20261114T235548.png`
- `results/otr04_google__gemma-4-31B-it_dev_20261114T200531.png`
- `results/otr04_google__gemma-4-31B-it_dev_20261114T214447.png`
- `results/otr04_google__gemma-4-31B-it_dev_20261115T011857.png`
- `results/otr06_Qwen__Qwen3.8-27B_dev_20261116T163554.png`
- `results/otr06_Qwen__Qwen3.8-27B_dev_instr_20261116T164153.png`
- `results/otr06_Qwen__Qwen3.8-27B_dev_instr_20261116T225429.png`
- `results/otr06_Qwen__Qwen3.8-27B_dev_instr_20261117T112805.png`
- `results/otr06_Qwen__Qwen3.8-27B_dev_sp_instr_20261116T173233.png`
- `results/otr06_Qwen__Qwen3.8-27B_dev_sp_instr_20261116T184729.png`
- `results/otr06_google__gemma-4-31B-it_dev_20261116T163738.png`
- `results/otr06_google__gemma-4-31B-it_dev_instr_20261116T163636.png`
- `results/otr06_google__gemma-4-31B-it_dev_instr_20261116T220317.png`
- `results/otr06_google__gemma-4-31B-it_dev_instr_20261117T110538.png`
- `results/otr06_google__gemma-4-31B-it_dev_sp_instr_20261116T171143.png`
- `results/otr06_google__gemma-4-31B-it_dev_sp_instr_20261116T184537.png`
- `results/otr07_Qwen__Qwen2.5-72B-Instruct_dev_instr_byctl_20261128T103232.png`
- `results/otr07_Qwen__Qwen2.5-72B-Instruct_test0_instr_byctl_20261128T193858.png`
- `results/otr07_Qwen__Qwen3.8-27B_dev_instr_20261117T203727.png`
- `results/otr07_Qwen__Qwen3.8-27B_dev_instr_byctl_20261121T121523.png`
- `results/otr07_Qwen__Qwen3.8-27B_test0_instr_byctl_20261126T122841.png`
- `results/otr07_allenai__Olmo-3.1-32B-Instruct_dev_instr_20261120T181440.png`
- `results/otr07_allenai__Olmo-3.1-32B-Instruct_dev_instr_byctl_20261121T120657.png`
- `results/otr07_google__gemma-4-31B-it_dev_instr_20261117T174528.png`
- `results/otr07_google__gemma-4-31B-it_dev_instr_byctl_20261121T122239.png`
- `results/otr07_google__gemma-4-31B-it_test0_instr_byctl_20261126T121203.png`
- `results/otr07_ibm-granite__granite-4.2-30b_dev_instr_20261120T181413.png`
- `results/otr07_ibm-granite__granite-4.2-30b_dev_instr_byctl_20261121T120556.png`
- `results/otr07_ibm-granite__granite-4.2-30b_test0_instr_byctl_20261126T134609.png`
- `results/otr07_meta-llama__Llama-3.3-70B-Instruct_dev_instr_byctl_20261128T043008.png`
- `results/otr07_meta-llama__Llama-3.3-70B-Instruct_test0_instr_byctl_20261128T155411.png`
- `results/otr07_microsoft__phi-4_dev_instr_20261120T180206.png`
- `results/otr07_microsoft__phi-4_dev_instr_byctl_20261121T120012.png`
- `results/otr08_Qwen__Qwen3.8-27B_dev_en-es-gl_20261117T203333.png`
- `results/otr08_google__gemma-4-31B-it_dev_en-es-gl_20261117T203351.png`
- `results/otr09_Qwen__Qwen2.5-72B-Instruct_dev_20261127T121538.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_20261118T162630.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_20261126T190545.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_bx-ditransitive_20261120T180517.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_bx-psych_20261120T182927.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_bx-transitive_20261120T180208.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_es_20261121T194155.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_gl_20261121T193403.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_ud-en_20261121T221010.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_wiki-en-neutral_20261123T035112.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_wiki-en-neutral_20261126T175026.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_wiki-en-real_20261123T033544.png`
- `results/otr09_Qwen__Qwen3.8-27B_dev_wiki-en-real_20261126T173841.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_20261119T095922.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_20261126T184334.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_bx-ditransitive_20261120T170100.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_bx-psych_20261120T171738.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_bx-transitive_20261120T165419.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_es_20261121T171302.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_gl_20261121T173017.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_ud-en_20261121T211600.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_wiki-en-neutral_20261123T013655.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_wiki-en-neutral_20261124T171453.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_wiki-en-real_20261123T005703.png`
- `results/otr09_allenai__Olmo-3.1-32B-Instruct_dev_wiki-en-real_20261124T171440.png`
- `results/otr09_google__gemma-4-31B-it_dev_20261118T164326.png`
- `results/otr09_google__gemma-4-31B-it_dev_20261118T184245.png`
- `results/otr09_google__gemma-4-31B-it_dev_20261126T184704.png`
- `results/otr09_google__gemma-4-31B-it_dev_bx-ditransitive_20261120T153204.png`
- `results/otr09_google__gemma-4-31B-it_dev_bx-psych_20261120T154903.png`
- `results/otr09_google__gemma-4-31B-it_dev_bx-transitive_20261120T153225.png`
- `results/otr09_google__gemma-4-31B-it_dev_es_20261121T154613.png`
- `results/otr09_google__gemma-4-31B-it_dev_gl_20261121T161508.png`
- `results/otr09_google__gemma-4-31B-it_dev_ud-en_20261121T214110.png`
- `results/otr09_google__gemma-4-31B-it_dev_wiki-en-neutral_20261123T013850.png`
- `results/otr09_google__gemma-4-31B-it_dev_wiki-en-neutral_20261124T152056.png`
- `results/otr09_google__gemma-4-31B-it_dev_wiki-en-real_20261123T004918.png`
- `results/otr09_google__gemma-4-31B-it_dev_wiki-en-real_20261124T151943.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_20261119T140015.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_20261126T175648.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_bx-ditransitive_20261120T135942.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_bx-psych_20261120T141847.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_bx-transitive_20261120T135009.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_es_20261121T142211.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_gl_20261121T142632.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_ud-en_20261121T210116.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_wiki-en-neutral_20261122T234839.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_wiki-en-neutral_20261124T125549.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_wiki-en-real_20261122T230337.png`
- `results/otr09_ibm-granite__granite-4.2-30b_dev_wiki-en-real_20261124T125605.png`
- `results/otr09_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T121453.png`
- `results/otr09_microsoft__phi-4_dev_20261119T093535.png`
- `results/otr09_microsoft__phi-4_dev_20261126T171238.png`
- `results/otr09_microsoft__phi-4_dev_bx-ditransitive_20261120T131342.png`
- `results/otr09_microsoft__phi-4_dev_bx-psych_20261120T131543.png`
- `results/otr09_microsoft__phi-4_dev_bx-transitive_20261120T131344.png`
- `results/otr09_microsoft__phi-4_dev_es_20261121T131940.png`
- `results/otr09_microsoft__phi-4_dev_gl_20261121T132125.png`
- `results/otr09_microsoft__phi-4_dev_ud-en_20261121T203310.png`
- `results/otr09_microsoft__phi-4_dev_wiki-en-neutral_20261122T222059.png`
- `results/otr09_microsoft__phi-4_dev_wiki-en-neutral_20261124T112148.png`
- `results/otr09_microsoft__phi-4_dev_wiki-en-real_20261122T222020.png`
- `results/otr09_microsoft__phi-4_dev_wiki-en-real_20261124T112104.png`
- `results/otr10_Qwen__Qwen3.8-27B_dev_en-es-gl_20261117T201155_active_transfer.png`
- `results/otr10_Qwen__Qwen3.8-27B_dev_en-es-gl_20261117T201155_main.png`
- `results/otr10_Qwen__Qwen3.8-27B_dev_en-es-gl_20261117T223550_active_transfer.png`
- `results/otr10_Qwen__Qwen3.8-27B_dev_en-es-gl_20261117T223550_main.png`
- `results/otr10_google__gemma-4-31B-it_dev_en-es-gl_20261117T202257_active_transfer.png`
- `results/otr10_google__gemma-4-31B-it_dev_en-es-gl_20261117T202257_main.png`
- `results/otr10_google__gemma-4-31B-it_dev_en-es-gl_20261117T225023_active_transfer.png`
- `results/otr10_google__gemma-4-31B-it_dev_en-es-gl_20261117T225023_main.png`
- `results/otr11_Qwen__Qwen3.8-27B_dev_20261117T222445.png`
- `results/otr11_google__gemma-4-31B-it_dev_20261117T213904.png`
- `results/otr12_Qwen__Qwen3.8-27B_dev_20261119T163027.png`
- `results/otr12_allenai__Olmo-3.1-32B-Instruct_dev_20261119T162348.png`
- `results/otr12_google__gemma-4-31B-it_dev_20261119T163429.png`
- `results/otr12_ibm-granite__granite-4.2-30b_dev_20261119T162310.png`
- `results/otr12_microsoft__phi-4_dev_20261119T161954.png`
- `results/otr13_Qwen__Qwen2.5-72B-Instruct_dev_20261128T093203.png`
- `results/otr13_Qwen__Qwen3.8-27B_dev_20261123T115050.png`
- `results/otr13_Qwen__Qwen3.8-27B_dev_bx-transitive_20261123T222212.png`
- `results/otr13_Qwen__Qwen3.8-27B_dev_src2_20261123T220826.png`
- `results/otr13_allenai__Olmo-3.1-32B-Instruct_dev_20261123T102917.png`
- `results/otr13_allenai__Olmo-3.1-32B-Instruct_dev_bx-transitive_20261123T201247.png`
- `results/otr13_allenai__Olmo-3.1-32B-Instruct_dev_src2_20261123T200328.png`
- `results/otr13_google__gemma-4-31B-it_dev_20261123T110732.png`
- `results/otr13_google__gemma-4-31B-it_dev_bx-transitive_20261123T190224.png`
- `results/otr13_google__gemma-4-31B-it_dev_src2_20261123T190206.png`
- `results/otr13_ibm-granite__granite-4.2-30b_dev_20261123T102154.png`
- `results/otr13_ibm-granite__granite-4.2-30b_dev_bx-transitive_20261123T173607.png`
- `results/otr13_ibm-granite__granite-4.2-30b_dev_src2_20261123T172932.png`
- `results/otr13_meta-llama__Llama-3.3-70B-Instruct_dev_20261128T033437.png`
- `results/otr13_microsoft__phi-4_dev_20261123T095044.png`
- `results/otr13_microsoft__phi-4_dev_bx-transitive_20261123T163250.png`
- `results/otr13_microsoft__phi-4_dev_src2_20261123T163040.png`
