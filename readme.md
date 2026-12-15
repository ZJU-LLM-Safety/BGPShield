## System Architecture

BGPShield consists of two core modules operating in a sequential pipeline:

### Overview

![BGPShield system pipeline](figs/system.png)

```
routing-anomaly-detection/
├── BGPShield/                   # Adaptive LLM BGP Encoder
│   ├── iterative_as_embeds.py   # Embed AS profiles
│   ├── train.py                 # train the Adapter
│   └── Adapter.py               # Lightweight Adapter
├── anomaly_detector/            # BGP Anomaly Detector
│   ├── diff_evaluator_routeviews.py    # SAM-ED path difference
│   ├── llm_report_anomaly_routeviews.py # Anomaly detection
│   ├── run.py                   # Shared pipeline options and paths
│   └── utils.py                 # Utility functions
├── routing_monitor/             # Route monitoring
│   ├── all_route_monitor.py     # Collect route changes from 40+ vantage points 
│   └── llmmonitor.py            # Compare AS paths with the RIB baseline
├── post_processor/              # Result aggregation
│   ├── alarm_postprocess_routeviews.py
│   ├── evidence.py
│   └── summary_routeviews.py
├── data/                        # Data storage
│   ├── bgpstream/
│   ├── caida_as_org/
│   ├── caida_as_rel/
│   └── routeviews/
└── pipeline.sh                  # One-command execution script
```

## Quick Start with pipeline.sh

The `pipeline.sh` script automates the entire BGPShield workflow, from data collection to anomaly report generation.

### Basic Usage

```bash
./pipeline.sh --year 2008 --month 2 --day 24 --hour 18 --minute 47 \
              --device 0 --dim 16 --type ribs
```

### Complete Parameter Reference

```bash
./pipeline.sh \
    --year YYYY \          # Event year (e.g., 2008)
    --month MM \           # Event month (1-12)
    --day DD \             # Event day (1-31)
    --hour HH \            # Event hour in UTC (0-23, default: 12)
    --minute MM \          # Event minute (0-59, default: 0)
    --device GPU_ID \      # GPU device ID (default: 0)
    --dim DIMENSION \      # Adapter output dimension (default 16, 0 for raw embeddings)
    --type DATA_TYPE \     # updates or ribs
    --model MODEL_ID \     # Encoder model (default 0)
    --epoches N \          # Adapter training epochs (default 150)
    --range HOURS \        # Hours on either side of the event (default 12)
    --bucket-minutes N \   # Detection window length (default 60)
    --ref-buckets N        # Number of preceding windows (default 1)
```

### Parameter Details

#### Required Parameters

- **`--year`, `--month`, `--day`**: Specify the BGP anomaly event date (UTC timezone)
  - Example: `--year 2008 --month 2 --day 24` for the YouTube hijack incident
  
#### Optional Parameters

- **`--device`**: GPU device ID for computation
  - Use `nvidia-smi` to check available GPUs
  - Example: `--device 0` (uses GPU 0)

- **`--dim`**: Enable/disable Adapter in ALBE
  - `16`: Apply Adapter to align and compress embeddings to BGP Space (dimension: 16) (recommended)
  - `0`: Use raw LLM BGP embeddings

- **`--type`**: BGP data source type
  - `updates`: Use UPDATE files (for recent events, post-2015)
  - `ribs`: Use RIB snapshots (for historical events or sparse data periods)

- **`--hour`, `--minute`**: Specify exact event time
  - Default: `12:00` UTC if not specified
  - Example: `--hour 18 --minute 47` for 18:47 UTC
  - **Data collection window**: ±12 hours from specified time

- **`--model`** selects the encoder
  - `0` DeepSeek-R1-0528-Qwen3-8B (default)
  - `1` Qwen3-1.7B-Base
  - `3` DeepSeek-R1-Distill-Llama-8B

- **`--bucket-minutes`** and **`--ref-buckets`** configure the detection and reference windows. By default each hour uses the preceding hour as its reference.

---

## Pipeline Workflow

The `pipeline.sh` script executes the following stages sequentially:

### Stage 1: AS Embedding Generation (ALBE Module)
- Downloads CAIDA AS relationship data
- Constructs AS profiles from archived data. The encoder’s optional AS Rank lookup defaults to off.
- Train ALBE with a contrastive loss 
- Generate adaptive LLM BGP embeddings (dimension: 16)

### Stage 2: Route Change Detection (BAD Module)
- Downloads RouteViews data (RIBs + UPDATEs)
- Collects route changes in chronological order across the ±12h window before scoring the batch

### Stage 3: Path Difference Computation
- Applies SAM-ED to compute semantic distances and select AS_SET representatives
- Divides the cumulative path difference by the number of aligned AS pairs (`aligned_count`)

### Stage 4: Anomaly Detection & Aggregation
- Excludes scores above the 99.7th percentile of the reference data and sets the threshold to the mean plus four standard deviations
- Aggregates anomalies into events
- Attributes responsible ASes

### Stage 5: Report Generation
- Checks archived RPKI, IRR, AS organization and relationship records
- Identifies anomaly properties
- Writes route-level explanations to `changes.csv` and event-level results to `summary.csv`
---


## Example Use Cases

### 1. YouTube Hijack (February 2008)

Historical event requiring RIB data:

```bash
./pipeline.sh --year 2008 --month 2 --day 24 --hour 18 --minute 47 \
              --device 0 --dim 16 --type ribs
```

**Note**: Events before 2015 should use `--type ribs` due to limited UPDATE file availability.

### 2. Vodafone Route Leak (April 2021)

Recent event with abundant UPDATE data:

```bash
./pipeline.sh --year 2021 --month 4 --day 16 --hour 12 --minute 0 \
              --device 1 --dim 16 --type updates
```

### 3. CelerBridge Hijack (August 2022) - Using Qwen3-1.7B-Base

Test with alternative LLM model:

```bash
./pipeline.sh --year 2022 --month 8 --day 17 --hour 12 --minute 0 \
              --device 0 --dim 16 --type updates --model 1
```

### 4. Recent Event (2025) - Testing Generalization

Evaluate on unseen events after LLM training cutoff:

```bash
./pipeline.sh --year 2025 --month 11 --day 6 --hour 12 --minute 0 \
              --device 0 --dim 16 --type updates
```
---
