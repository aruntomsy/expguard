---
title: "Detecting Silent Failures in Online Marketplace Experiments"
tags:
  - experimentation
  - marketplaces
  - reliability
  - diagnostics
  - interference
  - drift
authors:
  - name: Arun Thomas
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 2026-02-04
bibliography: references.bib
---

## Summary

Online controlled experiments (A/B tests) are a foundational tool for evaluating changes in large-scale software systems. Standard analysis techniques rely on assumptions such as correct randomization, independence of experimental units, and stationarity of system behavior over time. In practice, especially in two-sided marketplaces and machine learning–driven platforms, these assumptions are frequently violated in ways that are not immediately visible from standard experiment metrics.

We present **expguard**, an open-source diagnostic framework for detecting *silent failures* in online experiments. expguard operates on exported experiment datasets and provides reliability diagnostics for common failure modes, including sample ratio mismatch, instrumentation regressions, temporal drift, interference signals, and cannibalization effects across surfaces or channels. Rather than estimating causal effects under violated assumptions, expguard surfaces early warning signals that help practitioners determine whether experiment results are trustworthy before they are acted upon. The framework is designed to integrate with existing experimentation workflows and to fail safely when required inputs are unavailable.

## Statement of Need

Randomized controlled experiments are widely used in both research and industry to support data-driven decision making. In online experimentation, random assignment of users or requests to experimental arms enables causal inference under assumptions such as independence of units and correct randomization [@Imbens2015; @Kohavi2020]. In modern production systems, particularly online marketplaces and platforms with shared supply and demand, these assumptions are often violated.

Changes to ranking, pricing, or allocation mechanisms can induce **interference**, where treatment applied to one unit affects outcomes of other units [@Basse2017]. Similarly, treatment effects may be redistributed across product surfaces or channels, leading to **cannibalization**, where apparent gains in one surface offset losses in another without producing true net system improvement [@Holtz2020]. Operational issues such as logging bugs or partial rollouts can produce **sample ratio mismatch**, undermining randomization, while evolving user populations and system behavior introduce **temporal drift** that invalidates comparisons between early and late experiment phases.

Existing experimentation platforms primarily focus on experiment execution, assignment infrastructure, and metric computation. While some systems surface basic quality checks, they provide limited support for diagnosing interference, structured redistribution, and drift. As a result, unreliable experiment outcomes may pass standard significance thresholds and be acted upon, leading to incorrect product decisions.

There is therefore a need for a practical diagnostic layer that complements existing experimentation systems by identifying when core assumptions are likely violated. expguard addresses this need by providing modular diagnostics that surface reliability risks in exported experiment data before results are interpreted or deployed.

## Data Interface

expguard operates on a **long-form experiment table**, represented as a tabular dataset
(e.g., a pandas DataFrame). Each row corresponds to an observation associated with a
single **randomization unit** assigned to one experimental arm. This representation
matches the data exports produced by most large-scale experimentation systems.

### Required inputs

The following columns must be present:

- A column identifying the randomization unit.
- A column identifying the assigned experimental arm.
- One or more numeric outcome metrics.

### Optional inputs

Additional columns enable specific diagnostics:

- An event timestamp column.  
  Used for drift detection and time-based regression checks.

- A surface or channel identifier.  
  Used to detect cannibalization and structured redistribution across competing surfaces.

- A grouping dimension (for example, geographic region or market).  
  Used to detect interference via cross-arm correlations at the group level.

Diagnostics whose required inputs are not present are **skipped by design**. This allows
expguard to be applied incrementally, without requiring changes to upstream
instrumentation or experimentation infrastructure.

## Software Overview

expguard is implemented as a lightweight diagnostic layer that runs alongside existing experimentation platforms. It does not manage experiment assignment, traffic allocation, or metric logging. Instead, it consumes exported experiment data and evaluates a suite of diagnostic checks, each targeting a specific reliability risk.

Each diagnostic returns a standardized result consisting of a status (`pass`, `warn`, or `fail`), a concise summary, and optional detailed statistics. This uniform structure allows practitioners to quickly assess experiment health while retaining access to supporting evidence when deeper investigation is required.

The diagnostic suite includes the following checks:

- **Sample Ratio Mismatch (SRM).**  
  Compares observed arm counts against expected randomization ratios.

- **Instrumentation regression diagnostics.**  
  Detect asymmetric missingness and abrupt metric shifts that may indicate
  logging errors or data pipeline regressions.

- **Drift detection.**  
  Compares metric distributions between early and late experiment segments.

- **Interference diagnostics.**  
  Surfaces cross-arm correlations at the group level that violate independence
  assumptions.

- **Cannibalization diagnostics.**  
  Detect redistribution of outcomes across mutually exclusive surfaces or
  channels.
  
### Statistical checks used (brief)

expguard uses simple, interpretable statistics that are common in production monitoring and experimentation quality gates. For SRM, expguard uses a chi-squared goodness-of-fit test on arm counts to detect deviations from expected assignment ratios. For drift, expguard uses the **Population Stability Index (PSI)** to quantify the *magnitude* of distribution shift between early and late segments, and the two-sample **Kolmogorov–Smirnov (KS)** test to assess whether the two samples are likely drawn from the same distribution. For interference, expguard uses cross-arm correlations at a group aggregation level as a signal of coupling consistent with interference or shared shocks. For cannibalization, expguard measures surface-level share shifts and net lift to identify reallocative effects that can mask true system impact.

expguard is intentionally conservative: diagnostics surface *risk signals* rather than definitive judgments. The framework is designed to support human decision-making by highlighting conditions under which standard experiment interpretations may be unreliable.

## Relation to Prior Work

The foundations of randomized experimentation and causal inference are well established [@Imbens2015], and online controlled experiments are widely used in practice [@Kohavi2020]. Interference in experiments has been studied extensively in the causal inference and network experimentation literature, where violations of independence assumptions are known to bias standard estimators [@Basse2017]. In two-sided marketplaces, interference arises naturally due to shared supply and demand, motivating specialized experimental designs and analysis techniques [@Holtz2020].

Temporal drift and non-stationarity have been widely studied in machine learning, particularly in the context of monitoring deployed models and data streams [@Gama2014; @Hinder2024]. While this literature focuses primarily on predictive performance, the same distributional shifts undermine the validity of experiment comparisons over time.

expguard complements this prior work by operationalizing diagnostic signals for SRM, interference, drift, and cannibalization in a unified, practitioner-oriented toolkit that integrates with existing experimentation workflows.

## Availability

expguard is released under the MIT License. Source code, documentation, and examples are available at:

https://github.com/aruntomsy/expguard

## Conclusion

expguard provides a practical diagnostic framework for detecting silent failures in online experiments, particularly in complex marketplace and machine learning systems. By surfacing reliability risk signals before results are acted upon, expguard helps practitioners avoid decisions based on invalid experimental conclusions and strengthens trust in data-driven product development.
