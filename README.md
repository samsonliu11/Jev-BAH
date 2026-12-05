# Jev-BAH

Jev-BAH: Budget-Aware Hybrid Retrieval for Cost-Efficient Agent Skill Selection
Samson Liu, University of Alberta, ORCID 0009-0004-8868-022X
Software version 1.0.0rc5. Frozen research algorithms: release V9.8.2.

## Contents

1. [Jev-BAH](#1-jev-bah)
2. [Architecture](#2-architecture)
3. [Project structure](#3-project-structure)
4. [System requirements](#4-system-requirements)
5. [Installation](#5-installation)
6. [Quick start](#6-quick-start)
7. [Graphical interface](#7-graphical-interface)
8. [Dataset and model setup](#8-dataset-and-model-setup)
9. [Local experiments](#9-local-experiments)
10. [Remote execution](#10-remote-execution)
11. [Experiment results](#11-experiment-results)
12. [Reproducing the research](#12-reproducing-the-research)
13. [Testing](#13-testing)
14. [Troubleshooting](#14-troubleshooting)
15. [Citation](#15-citation)
16. [Licence](#16-licence)

A step-by-step operating manual is in [USER_GUIDE.txt](USER_GUIDE.txt).

## 1. Jev-BAH

An agent that has access to a large library of skills must choose the skill that fits each user request. Jev-BAH
studies when a paid decision model is worth calling for this choice, and records exactly what each choice costs.

### Candidate generation

For each task, hybrid retrieval ranks the SkillRet skill corpus twice: BM25 lexical ranking
(k1 1.2, b 0.75) and dense ranking with the MiniLM-L6-v2 sentence encoder. The two rankings complement each other:
BM25 rewards exact terms, the dense encoder rewards paraphrases. Reciprocal Rank Fusion (k 60, depth 100) merges
them into one ranking, and the top 20 skills form the candidate set.

### Routing

Two actions are available for every task:

| Action | Description |
| --- | --- |
| RAG | Take the first candidate of the fused ranking (no API request). |
| Jev | Send the task and its 20 candidates to the TypeSafe Jev model (`jev-1.14.0`) in one paid request. |

The deployed policy is the Agreement Gate: when the BM25 and dense rankings agree on the first candidate, the task
is answered by RAG; otherwise Jev is called. The research code also evaluates value-of-computation (VOC) policies:
a model calibrated on CALIBRATION_600 estimates, per task, the expected gain of a Jev call over RAG minus its cost
and latency expressed in the same unit, and calls Jev only when that value is positive (myopic) or when its 10th
bootstrap percentile is positive (risk-aware). VOC policies are compared with the gate at matched budgets.

### Budget accounting

Every paid request is reserved at its worst-case price before it is sent and settled from the
provider's token count afterwards, in a local SQLite ledger. A request with an unknown outcome stops the run and is
never retried. Fake Provider runs use a separate ledger and never send a request.

### Reproducibility

The algorithm package (research_core/src/jev_bah) is shipped byte-identical to the frozen research
release, and its file hashes are bound to the calibrated model and to the FRESH_1000 preregistration. The per-task
records of the three historical live rounds are included, so the reported analyses can be recomputed without an
API key. New experiments run the same frozen pipeline with the Fake Provider (synthetic responses, no cost) or
against the live API (paid, with your own key).


## 2. Architecture

```text
  User task (SkillRet query)
      |
  Hybrid retrieval over the skill corpus
      +-- BM25 ranking
      +-- MiniLM dense ranking
      |
  Reciprocal Rank Fusion -> 20 candidates
      |
  Online routing (Phase A)
      +-- Agreement Gate: BM25 top-1 = dense top-1 -> RAG choice, no request
      +-- otherwise -> one Jev request (reserved in the budget ledger before dispatch)
      |
  Selected skill per task
      |
  Experimental completion (Phase B, research rounds only)
      +-- one Jev request for every task that Phase A answered with RAG, so that both actions are
          observed on every task (paired evaluation); not part of ordinary use of the router
      |
  Evaluation: Hit@1 and exact-set accuracy against SkillRet labels, cost, latency, policy comparisons,
  statistical tests
      |
  Run folder: configuration, events, records, ledger, results
```


Offline reproduction starts after Phase B: it reads the stored per-task records of the historical rounds and
recomputes routes, evaluations and statistics. It sends no request.


## 3. Project structure

```text
  Jev-BAH/
  |-- data/  (13 files)
  |   |-- frozen_records/  (11 files)
  |   `-- models/  (2 files)
  |-- jevbah_public/  (29 files)
  |   |-- gui/  (3 files)
  |   `-- remote/  (9 files)
  |-- requirements/  (2 files)
  |-- research_core/  (117 files)
  |   |-- configs/  (8 files)
  |   |-- protocol/  (16 files)
  |   |   `-- CALIBRATED_SVOC/  (5 files)
  |   |-- src/  (69 files)
  |   |   `-- jev_bah/  (69 files)
  |   `-- tests/  (23 files)
  |-- tests/  (25 files)
  |   `-- fixtures/  (2 files)
  |-- tools/  (1 file)
  |-- .gitattributes  .gitignore  app.py  CITATION.cff  FILE_MANIFEST.csv  install.bat  install.sh
  |-- INSTALLATION.txt  KNOWN_LIMITATIONS.txt  launch.bat  launch.sh  LICENSE  NOTICE.txt  pyproject.toml
  `-- README.md  REPRODUCIBILITY.txt  requirements.txt  run.py  SHA256SUMS  THIRD_PARTY_NOTICES.txt  USER_GUIDE.txt
```


Top level

```text
  run.py                    entry point for the GUI and the command line (python run.py --help)
  app.py                    starts the GUI directly
  install.sh, install.bat   create ./.venv and install the pinned requirements (macOS/Linux, Windows)
  launch.sh, launch.bat     start the application with ./.venv, or with a suitable Python if there is none
  requirements.txt          pinned core requirements; requirements/ holds the realdata and live extras
  pyproject.toml            project metadata and test settings; the release runs from source (see section 5)
  tools/release_manifest.py writes and verifies FILE_MANIFEST.csv and SHA256SUMS
  FILE_MANIFEST.csv         every release file with size, SHA-256, category and frozen-core status
  SHA256SUMS                SHA-256 of every release file (sha256sum -c format)
  LICENSE, NOTICE.txt       Apache License 2.0 and the copyright notice
  THIRD_PARTY_NOTICES.txt   licences of the dependencies, datasets, model and API service
  CITATION.cff              citation metadata
  INSTALLATION.txt, REPRODUCIBILITY.txt, KNOWN_LIMITATIONS.txt, USER_GUIDE.txt   further documentation
```


jevbah_public/ (the application)

```text
  gui/app.py                GUI pages, plan review, run start and monitoring; gui/server_page.py: Server
                            Configuration page
  cli.py                    command-line options and the text menu
  engine.py                 experiment engine: run plan, budget checks, Fake/Live dispatch, run folder
  protocols.py              loads the frozen round protocols and maps rounds to SkillRet splits
  datasets.py               SkillRet and MiniLM download, verification by SHA-256, model import
  retrieval.py              progress reporting and the verified corpus-vector cache around the frozen retrieval
  budget.py                 budget limits, worst-case reservation, confirmation phrase, ledger summaries
  fake_provider.py          synthetic provider responses through the official SDK's mock transport
  secrets_store.py          API key handling: memory, environment, .env import, OS credential store, redaction
  tls.py                    verified TLS contexts and the free connection check
  offline.py                offline reproduction: recomputation and comparison with the frozen result files
  figures.py                figures and tables of the reproduced results
  monitor.py                Live Monitor model: progress, request counts, costs, CPU and memory
  environment.py            environment report and dependency preflight
  remote/                   optional SSH execution: settings and OpenSSH commands (ssh.py), probe, deployment,
                            job lifecycle (client.py, agent.py, lifecycle.py)
  paths.py, settings.py, terminal.py   app-data locations, saved settings, terminal output
```


research_core/ (frozen research code and protocol)

```text
  src/jev_bah/retrieval/    BM25, dense encoder, hybrid fusion, candidate store
  src/jev_bah/selection/    RAG selector and the Jev choice request
  src/jev_bah/controller/   routing features, decision gate, budget guard (programme ledger)
  src/jev_bah/voc/          utility and VOC policies, cost model, calibrator, offline evaluator
  src/jev_bah/calibrated/   calibrated models, confirmatory analysis, FRESH_1000 execution (Phase A/B)
  src/jev_bah/evaluation/   metrics, gold-label semantics, oracle bounds, paired statistical tests
  src/jev_bah/provider/, runtime/, h2/   provider gateway, run orchestration and ledger adapter,
                            selective-VOC research variant
  protocol/                 task-id lists of each round, preregistrations, task exposure registry, round settings
  configs/                  frozen experiment configuration and the provider price snapshot
  tests/                    tests of the frozen package
  FROZEN_CODE_MANIFEST.json original and shipped SHA-256 of every frozen file
```


data/

```text
  frozen_records/           per-task derived records and result files of CALIBRATION_600, FINAL_1000, FRESH_1000
  models/                   calibrated VOC model (JSON) and the MiniLM file hashes (the weights are not included)
```


tests/                      application tests; fixtures/ holds the sanitized FRESH_1000 event log and receipt


## 4. System requirements

```text
  Python      3.10, 3.11 or 3.12 (3.13 is not supported: no numpy 1.26.4 build)
  Tested      macOS 14 (Intel), Python 3.12. Linux was tested as a remote server only. Windows, Apple Silicon,
              Python 3.10 and 3.11 have not been tested (KNOWN_LIMITATIONS.txt).
  CPU         any; no GPU is needed (the frozen MiniLM encoder runs on the CPU)
  Disk        about 300 MB for the core environment, about 3 GB more for the realdata extras
```


```text
  Use case                     Packages              Data                                 Network
  Offline reproduction         core                  included                             none
  Fake Provider, synthetic     core                  included                             none
  Fake Provider, SkillRet      core + realdata       SkillRet split + MiniLM (user)       none after download
  Live Experiment              core + realdata       SkillRet split + MiniLM (user)       api.typesafe.ai, paid key
  Remote execution             core on this computer, OpenSSH client; Python 3.10-3.12 with venv on the server
```


```text
  Core packages: numpy, scipy, scikit-learn, matplotlib, PyYAML, filelock, certifi, truststore, pytest,
  typesafe-sdk (exact versions in requirements.txt). Realdata extras: sentence-transformers, transformers, torch.
  Live extras: keyring (OS credential store). The GUI needs Tkinter.
  Measured on the test machine (Intel Core i9, 8 cores, 16 GB RAM, macOS 14, Python 3.12.9):
    offline reproduction                       15 s, peak memory 0.3 GB
    synthetic Fake run, 10 tasks               2 s, peak memory 0.1 GB
    SkillRet Fake run, 10 tasks, first run     210 s (encodes 6,006 skills on the CPU), peak memory 1.1 GB
    the same run with the index cache          14 s
```


## 5. Installation
Jev-BAH runs from its source folder. The installers create ./.venv inside that folder; nothing is installed system
wide, and pip install . is not used (pyproject.toml declares no installable package).

macOS and Linux

```text
  git clone https://github.com/samsonliu11/Jev-BAH.git
  cd Jev-BAH
  ./install.sh                      core: offline reproduction and synthetic Fake runs
  ./install.sh --realdata           adds local SkillRet retrieval (required for SkillRet and Live runs)
  ./install.sh --realdata --live    adds the OS credential store for API keys
```


Windows

```text
  git clone https://github.com/samsonliu11/Jev-BAH.git
  cd Jev-BAH
  install.bat
  install.bat realdata
  install.bat live
  install.bat accepts one option per call; run it again to add the other extra.
```


Manual installation

```text
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -m pip install -r requirements/realdata.txt      optional
  .venv/bin/python -m pip install -r requirements/live.txt          optional
```


Check the installation

```text
  python3 tools/release_manifest.py verify          all files match SHA256SUMS and FILE_MANIFEST.csv
  ./launch.sh --check-environment                   Python, packages, data, Tkinter and TLS sources
```


On Debian or Ubuntu, install the python3-tk package for the GUI.


## 6. Quick start

```text
  ./launch.sh                                            open the GUI (Windows: launch.bat)
  ./launch.sh --check-environment                        environment report
  .venv/bin/python run.py --offline --no-color           recompute the frozen results (no API, no cost)
  .venv/bin/python run.py --fake-demo --tasks 10         10-task Fake Provider run (synthetic, no cost)
```


The offline run ends with "Result REPRODUCED (8/8 checks)". The Fake run ends with "Status
TESTED_WITH_FAKE_PROVIDER" and prints its run folder. Outputs go to ~/Jev-BAH-Public-Runs unless --output DIR or
JEVBAH_OUTPUT is set.


## 7. Graphical interface
The left sidebar lists the pages, a Theme selector and the current run state.

Home

```text
  Shows the version, frozen algorithm release and the three modes. Buttons: Check Environment, Offline
  Reproduction, Fake Provider (starts a synthetic Fake run with the current Experiment settings), Open Release
  Folder.
```


API Configuration

```text
  Needed only for Live Experiment. Enter the key under Key and press Use Key (memory only), or enter a variable
  name under Variable and press Load from Environment (default TYPESAFE_API_KEY), or press Import API Key from
  .env… to read one named variable from a .env file. With the live extras, Save to Credential Store, Load from
  Credential Store and Delete from Credential Store use the OS credential store. Free Connection Check performs
  a TLS handshake with api.typesafe.ai without sending a request; the page then shows "TLS Connection" and
  "API Key" states. A key is never written to settings or logs.
```


Server Configuration

```text
  Optional remote execution over SSH (section 10). Local (this computer) is the default.
```


Dataset

```text
  SkillRet: enter or choose (Choose…) the folder that contains data/queries and data/skills, then press Verify,
  or press Download to fetch the split of the selected round. Dense Model (MiniLM): Choose…, Verify, Import
  (copies a verified folder into the app-data folder) or Download. Retrieval Index Cache: reuse of the verified
  corpus vectors, and Clear Index Cache. The status list shows each file as VERIFIED, MISSING or HASH_MISMATCH.
```


Experiment

```text
  Mode: Paper Reproduction (a whole frozen round: FRESH_1000, FINAL_1000 or CALIBRATION_600 under Round) or
  Custom (the first N FRESH_1000 tasks; Custom N from 1 to 1000; Label names the run). Provider: Fake Provider
  (synthetic, no cost) or Live Experiment (TypeSafe API, paid). Candidates: Synthetic (Fake Provider only) or
  SkillRet (BM25 + dense RRF, top 20, local). Execution: Local or Remote (Server Configuration). Output: the
  results folder. Review Plan lists tasks, requests, worst-case cost and any problem that blocks the run.
```


Budget

```text
  Limits (required for Live Experiment): Max Requests, Max USD (0.001376256 USD is reserved per request) and
  Max Minutes (optional). Fixed Safety Settings are shown and cannot be changed. Show Ledger and Costs lists the
  local Live ledger.
```


Live Monitor

```text
  Start Run reviews the plan and starts the run (a Live run first asks for the typed confirmation phrase). The
  page shows retrieval stages, Phase A (Agreement Gate), Phase B (Completion), request count, costs, CPU and
  memory. Stop ends the run after the current task. Refresh, Reconnect and Download Results act on remote runs.
  Open Folder opens the run folder; Replay FRESH_1000 replays the sanitized historical event log; Diagnostic
  Report shows the run's checks.
```


Results

```text
  Offline Reproduction, Export Figures (PNG, PDF, SVG), Export Results (CSV, JSON) and Open Run Folder. The table
  shows each metric with its evidence class: HISTORICAL, SYNTHETIC or LIVE.
```


First run: a 10-task Fake Provider experiment

```text
  1. Run ./launch.sh (Windows: launch.bat).
  2. Home: press Check Environment and confirm that the core packages are reported as available.
  3. Experiment: select Custom, set Custom N to 10 and Label to first-run.
  4. Select Fake Provider, Synthetic and Local. Keep the Output folder or choose another.
  5. Press Review Plan. The plan lists 10 tasks and no problem.
  6. Live Monitor: press Start Run. Phase A and Phase B fill; the status becomes TESTED_WITH_FAKE_PROVIDER.
  7. The monitor shows "Actual API Expenditure 0 USD" and a simulated cost.
  8. Press Open Folder to inspect the run folder (section 11), or open Results to see the run's metrics.
```


## 8. Dataset and model setup
Offline reproduction and synthetic Fake runs need no download. SkillRet candidates and Live runs need:


```text
  SkillRet benchmark (Apache-2.0)
    https://huggingface.co/datasets/anonymous-ed-benchmark/SKILLRET, revision
    2952a620e1ed7cd7037934d96ac918f44da03e1e (v1.1-review)
    test split   data/queries/test.jsonl (6.1 MB), data/skills/test.jsonl (117.6 MB)    FINAL_1000, FRESH_1000, Custom
    train split  data/queries/train.jsonl (54.3 MB), data/skills/train.jsonl (187.9 MB) CALIBRATION_600
    Expected layout: <folder>/data/queries/<split>.jsonl and <folder>/data/skills/<split>.jsonl
```


```text
  all-MiniLM-L6-v2 (Apache-2.0)
    https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
    Ten files (model.safetensors, tokenizer and configuration files, 1_Pooling/config.json), about 90 MB.
```


Obtain them in one of three ways:

```text
  Download   Dataset page, Download (the split follows the Round on the Experiment page). Files go to the
             app-data folder and are verified by SHA-256 during download.
  Local copy Choose… a folder you already have, then Verify. For the model, press Import to copy the verified
             files into the app-data folder.
  Manual     download the files listed above into the expected layout, then Choose… and Verify.
```


Every file is checked against the SHA-256 values in jevbah_public/datasets.py (SkillRet) and
data/models/minilm_manifest.json (MiniLM). A file that does not match is reported as HASH_MISMATCH and the run is
blocked. Datasets and model weights are never included in this repository.

Index cache: the first SkillRet run encodes the skill corpus (6,006 skills for the test split) with MiniLM and
stores the verified vectors in the app-data folder (index_cache). Later runs reuse them when the dataset, model,
code and retrieval settings are unchanged; candidates are identical with and without the cache. Turn reuse off or
press Clear Index Cache on the Dataset page.

App-data folder: macOS ~/Library/Application Support/Jev-BAH-Public; Windows %APPDATA%\Jev-BAH-Public; Linux
~/.local/share/jev-bah-public. Override with JEVBAH_HOME.


## 9. Local experiments
Experiment mode decides which tasks run; the provider decides who answers the Jev requests.


```text
  Experiment mode       Tasks
  Paper Reproduction    the complete frozen task list of FRESH_1000, FINAL_1000 or CALIBRATION_600
  Custom                the first N FRESH_1000 tasks (N = 1 to 1000), labelled CUSTOM
```


```text
  Provider              Behaviour
  Fake Provider         synthetic responses through the official SDK's mock transport; no network, no cost;
                        results are labelled SYNTHETIC
  Live Experiment       real requests to jev-1.14.0 with your key; paid; results are labelled LIVE
```


```text
  Candidates            Source
  Synthetic             generated candidate sets; Fake Provider only; no dataset needed
  SkillRet              hybrid retrieval over your verified SkillRet copy; needs the realdata extras
```


Offline reproduction

```text
  .venv/bin/python run.py --offline --no-color --output ~/jevbah-results
  GUI: Home or Results, Offline Reproduction.
```


Fake Provider runs

```text
  .venv/bin/python run.py --fake-demo --tasks 10                         Custom, first 10 tasks, synthetic
  .venv/bin/python run.py --fake-demo --round FINAL_1000                  a whole round, synthetic
  For SkillRet candidates use the GUI: Experiment, Candidates: SkillRet, after the Dataset page shows the split and
  the model as verified.
```


Live Experiment

```text
  1. Install the realdata extras and verify the SkillRet split and MiniLM on the Dataset page.
  2. API Configuration: configure the key (Use Key, Load from Environment, Import API Key from .env… or the
     credential store).
  3. Experiment: choose the mode and round, Live Experiment, SkillRet candidates, Local.
  4. Budget: enter Max Requests and Max USD. Max Requests must cover the planned requests; Max USD must cover
     0.001376256 USD for each of them. Max Minutes is optional.
  5. Review Plan shows tasks, the request limit and the worst-case cost.
  6. Live Monitor: Start Run, then type the confirmation phrase shown, for example
     RUN CUSTOM 20 REQUESTS MAX USD 0.03, and press Start Paid Run.
  The run reserves each request before dispatch, stops at the first request with an unknown outcome, never
  retries, and stops when a limit is reached. Stop ends it after the current task. The internal budget limit is
  not a provider billing cap; keep provider-side limits as well. A local programme ledger caps all Live runs on
  this computer at 40 USD.
```


## 10. Remote execution
Runs can execute on your own Linux server over SSH. This computer needs the OpenSSH client; the server needs Python
3.10-3.12 with venv. The example values below are placeholders.


1. SSH connection: Server Configuration, Server: Hostname / IP server.example.org, SSH Port 22, Username researcher. Alternatively set SSH Config Host to a Host entry of your ~/.ssh/config.
2. Authentication: agent (ssh-agent), key (SSH Key File, the path to your private key; the key is read only by ssh), config (SSH Config Host) or interactive (password or one-time code in a dialog).
3. Host key: Test Connection shows the server's key fingerprint; compare it with the server's real fingerprint and confirm. The key is stored in the app's own known_hosts file; a changed key is refused.
4. Remote Working Directory: a dedicated folder, for example ~/jevbah-work. It must be empty or created by this app; existing folders with other content are never overwritten.
5. Remote Python: the interpreter used to create the server environment, for example python3.
6. CPU Threads and Device: threads for the run; cuda reserves a GPU (GPU Device ID) but the frozen encoder runs on the CPU.
7. Process Mode decides how the run stays alive:
   - Persistent SSH (default): the run lives inside one SSH connection that the app keeps open. Select it for servers that end every process when a session closes. Closing the app or losing the connection stops the run.
   - Detached Process: the run continues after the session ends. Available after Check Process Modes has verified that the server keeps such processes alive.
   - SLURM: submitted with sbatch using SLURM Partition, SLURM Account, SLURM Time Limit, SLURM Memory and SLURM GPUs. Tested with stub commands only.
8. Connection: Test Connection, then Connect. Refresh Resources lists OS, Python, CPU, RAM, disk, GPU, the working folder and the scheduler.
9. Deployment: Deploy uploads this release (no keys, .env, .venv, logs or ledgers) and checks every file hash; Update deploys a new version; Check Environment and Verify report the deployed version and mismatches.
10. Install Dependencies creates `<working directory>/venv` on the server and installs the pinned requirements (no sudo; the server's Python is not changed).
11. Data: Upload Local Copies sends your verified SkillRet split and MiniLM files; or Download SkillRet and Download Model fetch the pinned files on the server; or enter Remote SkillRet Folder and Remote Model Folder for copies already on the server.
12. Remote Data, Check verifies the server copies by SHA-256.
13. Experiment page: set the mode, provider and candidates, Execution: Remote (Server Configuration), then Review Plan. A Live run on the server needs Remote API Credential: server_env (the key in Server Variable Name on the server, preferred) or session_key (this session's key, sent over the SSH connection's standard input with your consent for each run).
14. Live Monitor: Start Run submits the run once. Progress comes from server heartbeats; Refresh asks for the current state and Reconnect reattaches after a network interruption. A lost connection never resubmits.
15. Stop asks the server to stop this job; only this job's own process is signalled.
16. Download Results copies the run folder to `<Output>/remote-<job id>/` and checks it against the server's manifest. A mismatch is set aside as .REJECTED; a file that contains a key is set aside as .QUARANTINED.

## 11. Experiment results
Runs are written to ~/Jev-BAH-Public-Runs (change with --output, JEVBAH_OUTPUT or the Output field).

Run folder public-<fake|live>-<round or CUSTOM>-<UTC time>-<id>/

```text
  RUN_CONFIG.json                 configuration and plan of the run
  events.jsonl                    event log (stages, Phase A/B progress, requests, costs)
  PUBLIC_RUN_SUMMARY.json         status, tasks completed, requests, settled and unknown USD, evidence class
  execution/RESULT.json           final result and checks
  execution/paired_records.json   per-task paired records (RAG and Jev outcomes, cost, latency)
  execution/frozen_routes.json    routes of the frozen policies
  execution/evaluation.json       Hit@1, exact-set accuracy, invocation rate, cost and utility per policy
  execution/confirmatory_scores.json, confirmatory_analysis.json   VOC scores and hypothesis tests
  execution/RECONCILIATION.json   ledger reconciliation of requests and costs
  execution/ONLINE_SEAL.json, SELECTIONS_SEAL.json, run_binding.json, CANARY.json   integrity seals
  execution/online/, execution/journal/   per-task routing decisions and request journal
  fake_ledger/programme.sqlite    request ledger of a Fake run (Live runs use the app-data ledger folder)
  rag/candidates.json             candidate records (SkillRet runs)
```


Offline reproduction folder offline-reproduction-<UTC time>/

```text
  offline_reproduction.json       recomputed results of all rounds, checks and status
  reproduction_checks.csv         the 8 comparisons with the original result files
  FINAL_1000_policy_metrics.csv, FRESH_1000_policy_metrics.csv     metrics per policy
  figures/                        policy Hit@1, cost-quality, repair-regression, matched-budget curve and
                                  Phase A/B counts (PNG, PDF, SVG)
```


Evidence classes: HISTORICAL (frozen records of the original runs), SYNTHETIC (Fake Provider) and LIVE (your
paid run). Fake runs report "Actual API Expenditure 0 USD" and a simulated cost; Live runs report settled,
reserved, unknown and remaining amounts.

Release integrity: FILE_MANIFEST.csv and SHA256SUMS cover every file of this repository; verify with
python3 tools/release_manifest.py verify.


## 12. Reproducing the research

```text
  .venv/bin/python run.py --offline --no-color
```


Historical rounds (records in data/frozen_records):

```text
  CALIBRATION_600   600 SkillRet train-split tasks; data for fitting the VOC model
  FINAL_1000        1,000 SkillRet test-split tasks; evaluation of the frozen policies
  FRESH_1000        1,000 unused SkillRet test-split tasks; preregistered run with Phase A (online Agreement
                    Gate) and Phase B (completion of every bypassed task)
```


The command refits the CALIBRATION_600 model, recomputes the frozen routes and evaluations of FINAL_1000 and
FRESH_1000 and the FRESH_1000 confirmatory analysis, and compares each with the result file of the original run
(8 comparisons, tolerance 1e-12, 1e-9 for refit parameters). Status REPRODUCED means all 8 match. Main FRESH_1000
values printed by the command:


```text
  Hit@1: Always-RAG 0.609, Always-Jev 0.771, online Agreement Gate 0.769, observed two-action oracle 0.818
  Phase A: 653 Jev requests, 347 tasks answered by RAG (34.7 %); Phase B: 347 completion requests
  Gate minus Always-Jev: -0.002 Hit@1 (95 % CI -0.010 to 0.006); reported as an estimate, the confirmatory
  non-inferiority claim was withdrawn before any FRESH_1000 outcome was seen
  H2 (online skipping): CONFIRMED. H3 (matched-budget VOC versus gate at 392 calls): NOT_CONFIRMED
  Jev cost of the round: Always-Jev 0.107 USD, online gate 0.070 USD (historical expenditure)
```


Offline reproduction recomputes statistics from stored records; it does not repeat the live experiments and sends
no request (current API cost 0 USD). The Jev selections themselves are not redistributed, so the Jev answers
cannot be re-checked offline. A new Live run queries the current service and is a replication, not the
preregistered experiment: the FRESH_1000 tasks are already exposed. REPRODUCIBILITY.txt describes the frozen
settings and maps each proposition of the manuscript to code and checks.


## 13. Testing

```text
  .venv/bin/python -m pytest tests                                        application tests
  cd research_core && PYTHONPATH=src ../.venv/bin/python -m pytest tests  frozen research-core tests
  .venv/bin/python run.py --offline --no-color                            offline reproduction
  python3 tools/release_manifest.py verify                                release file integrity
```


Optional:

```text
  JEVBAH_TEST_SKILLRET_DIR=<SkillRet folder> JEVBAH_TEST_MODEL_DIR=<MiniLM folder> .venv/bin/python -m pytest tests
      adds a Fake run on your local SkillRet copy (real retrieval and index cache)
  JEVBAH_TEST_SSHD=1 .venv/bin/python -m pytest tests
      adds the remote-execution tests in tests/test_remote.py that run against an isolated sshd started by the
      tests on 127.0.0.1 (needs the OpenSSH server programs); the other remote tests always run with stubs
```

The tests send no request to the TypeSafe API.

Before every commit to the repository, run python3 tools/release_manifest.py verify. It fails on any file that
the manifests do not list, such as an accidentally copied source tree, and on any missing or changed file.
After an intended change, run python3 tools/release_manifest.py write, then verify again.


## 14. Troubleshooting

```text
  LOCAL_DEPENDENCIES_MISSING: numpy ...      the Python in use lacks the core packages. Run ./install.sh
                                             (install.bat), then start with ./launch.sh (launch.bat).
  missing sentence_transformers or torch     run ./install.sh --realdata (install.bat realdata).
  keyring not installed                      the credential-store buttons are disabled; run ./install.sh --live
                                             or use Use Key / Load from Environment.
  "requires Python 3.10, 3.11 or 3.12"       install Python 3.12, delete .venv and run the installer again.
  GUI unavailable ... starting the text menu Tkinter or a display is missing. macOS: python.org installer;
                                             Debian/Ubuntu: python3-tk. Or use ./launch.sh --cli.
  SkillRet: MISSING or HASH_MISMATCH         the folder must contain data/queries/<split>.jsonl and
                                             data/skills/<split>.jsonl of revision 2952a620; download again.
  Model: verified; use Import to install     press Import. MODEL_FILE_HASH_MISMATCH: replace the named file.
  TLS: UNTRUSTED_CERTIFICATE_AUTHORITY       install the proxy or company CA in the OS trust store, or set
                                             SSL_CERT_FILE. DNS_LOOKUP_FAILED / CONNECTION_TIMEOUT: check network.
  SSH_HOST_KEY_NOT_VERIFIED                  confirm the fingerprint with Test Connection. A changed host key
                                             is always refused.
  SSH_AUTHENTICATION_FAILED                  check Username, the key file or ssh-agent, or the SSH Config Host.
  REMOTE_NOT_DEPLOYED / REMOTE_DEPENDENCIES_MISSING   press Deploy, then Install Dependencies, then Test
                                             Connection. Nothing was submitted.
  DETACHED_MODE_NOT_VERIFIED                 run Check Process Modes or select Persistent SSH.
  Persistent SSH run shows UNKNOWN           the connection ended. Press Reconnect, then Refresh; the run is never
                                             resubmitted. Use SLURM for long runs where available.
  Run blocked: USER_LIMITS_REQUIRED, SKILLRET_DATA_NOT_VERIFIED, DENSE_MODEL_NOT_VERIFIED,
  LIVE_REQUIRES_REAL_SKILLRET_CANDIDATES     fill Max Requests and Max USD, verify the data and model on the
                                             Dataset page, or select SkillRet candidates.
  DOWNLOAD_FOLDER_EXISTS                     an earlier download of this job exists; move it or choose another
                                             Output folder.
  DOWNLOAD_INTEGRITY_FAILED                  the copy did not match the server manifest; press Download Results
                                             again after moving the .REJECTED folder.
```

Error dialogs show "What to do:" with the next step for these codes.


## 15. Citation
Cite the software with the metadata in CITATION.cff (GitHub: "Cite this repository"):


```text
  Samson Liu. Jev-BAH (version 1.0.0rc5). Software. https://github.com/samsonliu11/Jev-BAH
```


The accompanying research manuscript, "Jev-BAH: Budget-Aware Hybrid Retrieval for Cost-Efficient Agent Skill
Selection", is not yet published; CITATION.cff will be updated with its publication details. Please also cite the
SkillRet benchmark and the all-MiniLM-L6-v2 model.


## 16. Licence
The original Jev-BAH source code, scripts, tests and documentation are licensed under the Apache License 2.0
(LICENSE, NOTICE.txt). Third-party packages, the SkillRet and SRA-Bench data, the MiniLM model and the TypeSafe API
keep their own licences and terms; see THIRD_PARTY_NOTICES.txt.
