# Where AI Is Used vs. Where Automation Was Predicted

An empirical analysis of frontier-LLM adoption across **756 U.S. occupations**, testing whether AI is showing up in the jobs that pre-LLM automation models flagged as most at risk — or in different ones.

**TL;DR:** Observed AI usage correlates **positively** with occupational wages (Spearman ρ = +0.29, p < 1e-15) and **negatively** with prior automation-risk scores (ρ = −0.22, p < 1e-6). The high-skill cognitive occupations where AI is used most — software developers, programmers, systems analysts — are precisely the ones that earlier "probability-of-computerisation" models rated as *low* risk. LLMs are landing on a different part of the labor market than the previous automation literature predicted.

## Data

[Anthropic Economic Index](https://www.anthropic.com/news/the-anthropic-economic-index) public release — *"Which Economic Tasks are Performed with AI?"* — which maps millions of anonymized Claude conversations onto O*NET occupational tasks. Joined to:

- `onet_task_statements.csv` — O*NET task → occupation (SOC) mapping
- `wage_data.csv` — median wage, Job Zone (required preparation, 1–5), and a prior automation-risk score (`ChanceAuto`, 0–99) per occupation

Released under CC-BY-4.0 by Anthropic. See `data/README.md`.

## Method

1. Normalize task text and join task-level usage shares to their O*NET occupations (3,513 / 3,514 tasks matched).
2. Aggregate to an occupation-level AI-usage share (sum of constituent task shares).
3. Merge with wage, skill level, and prior automation-risk; compute Spearman correlations and a wage-decile usage curve.

## Findings

| Relationship | Spearman ρ | p | n |
|---|---|---|---|
| AI usage vs. median wage | +0.29 | 2.7e-16 | 756 |
| AI usage vs. Job Zone (skill) | rising | — | 756 |
| AI usage vs. prior automation-risk | **−0.22** | 1.7e-06 | 446 |

The negative correlation with prior automation-risk is the headline. The six occupations with the highest observed AI usage all sit *below* the median predicted-risk score:

| Occupation | Prior risk | AI usage share | Median wage |
|---|---|---|---|
| Computer Programmers | 48 | 5.06% | $84,280 |
| Software Developers, Systems | 13 | 4.50% | $110,000 |
| Software Developers, Applications | 4 | 2.94% | $103,620 |
| Web Developers | 21 | 2.27% | $69,430 |
| Computer Systems Analysts | 1 | 1.89% | $88,740 |
| Network & Systems Administrators | 3 | 1.40% | $82,050 |

![AI usage vs automation risk](figures/03_aiusage_vs_autorisk.png)

## Caveats

- Usage reflects the Claude.ai conversation sample, not all AI use economy-wide.
- Tasks shared across occupations are counted under each, which can inflate broad occupations.
- The automation-risk score is a single prior estimate, not ground truth; the comparison is descriptive, not causal.

## Reproduce

```bash
pip install -r requirements.txt
python analysis.py   # writes figures/ and results/
```

## License

Analysis code: MIT. Underlying data: CC-BY-4.0 (Anthropic Economic Index).
