# Evidence-Aware Scope and Abstention (EASA) for Reliable Question Answering over Versioned Software Documentation

**Muhammad Abdullah Ahmad** · Independent researcher, Lahore, Pakistan · Author preprint · 30 December 2026

> **Which default can you trust when the manual and sample disagree?** In a provisional audit across six projects, the answer changes when we count each setting once. Eleven releases of a single setting explain why.

[Document disagreements](#7-document-disagreements) · [Results](#8-selective-answering-results) · [Human review](#a1-human-review) · [Replication](#b-replication-details) · [References](#references)

## Abstract

When a software manual and a configuration sample disagree, which better predicts
the initial value in code? Across six projects, 588 of 7,398 matched records showed a
mismatch. A provisional audit retained 38 conflicts across 13 settings. Code matched
the sample in 21 cases, the manual in 16 and neither in one. Counting settings
reversed the lead, seven to five for the manual. One reviewer agreed with the study
key on 122 of 165 items, close to chance under the observed label frequencies.

In a separate evaluation of 1,156 generated questions, Evidence-Aware Scope and Abstention
(EASA) made 1,040 correct decisions, compared with 907 for a metadata filter. Blocking requests
for absent entries recovered 105 of the 133 additional successes. Direct lookup of stored readings
yielded 1,045 correct decisions. Repairing a parser and expanding candidate selection closed the
five-decision gap.

The evidence favours checking identity, release and applicability before ranking passages. It also
shows why a sample cannot serve as an unconditional answer key. The generated questions share
a catalogue with the lookup method, so these results do not establish comparative performance
on naturally worded requests.

Keywords selective question answering, software documentation, configuration defaults, evidence conflicts, version metadata

## 1 Introduction

In release 0.60.0 of containers.conf, a developer looking up pids_limit encounters two plausible
numbers. The manual heading gives 1024. A commented configuration line gives 2048. The Go
initialiser assigns 2048, yet a rootless execution path can return zero. Reporting just one number
would hide which question the source answers.

A user asks for the default value of image_build_format in version 0.60.0 of containers.conf. The
metadata filter returns oci from an entry for image_default_format. Both identifiers concern
images, but the release lacks the requested entry in our collection. The filter quietly substitutes a
different question.

A second problem arises when the setting exists in several releases. A question about
allow_anonymous in Mosquitto has different answers in the sampled 1.x and 2.x manuals. Without
a release, a useful response explains the dependency. A maintainer faces a different question
when two sources for the same release appear to disagree. This calls for scrutiny of both sources,
including whether a configuration line is merely an example.

These cases motivate two evaluations. The first measures disagreement in a matched document
collection. The second measures whether a retrieval system answers or declines appropriately.

Disputed same-release values are excluded from the answer key. Consequently, the answering
experiment does not test resolution of those disputes.

### 1.1 Research questions

RQ1. Which release-matched discrepancies remain after contextual review? When the two sources
differ, which one agrees with the implementation’s initial value?

RQ2. Which checks reduce the number of alerts a reviewer must inspect, and which labelled
conflicts do those checks discard?

RQ3. How much of the difference between a metadata filter and EASA remains after blocking
missing entries? Does EASA outperform direct lookup of extracted values?

RQ4. What happens when questions are rephrased, identifiers are misspelled or version information
becomes incomplete?

### 1.2 Contribution

The study connects a release-level audit to a question-level analysis of abstention. Its main
diagnostic separates the benefit of rejecting absent entries from the remaining benefit of exact
matching and version checks. Additional analyses test direct lookup and derive the expected cost
of an incomplete catalogue. These comparisons were added after seeing the original results and
are exploratory.

The answering evaluation uses questions generated from English manuals. A separate experiment
tests identifier matching on a seventh project, scikit-learn, using its constructor signatures as a
second source. All retrieval methods share a rule-based reader. This design makes it possible to
compare evidence selection while keeping extraction fixed. It also means that a shared reading
error can defeat every method.

### 1.3 Unit of analysis

The document audit counts product–setting–release records. The alert study groups repeated
comparisons into review items. The answering study counts questions. A conflict lasting eleven
releases can therefore contribute eleven records, one alert and no directly disputed question.

Keeping these units separate is essential when interpreting the reported rates.

## 2 Related work

### 2.1 Disagreement in software artefacts

A maintainer investigating a mismatch has two plausible explanations before reading a single line
of code. The prose may be stale, or the implementation may violate the intended behaviour. The
iComment study makes this distinction for source comments (Tan et al., 2007). Work on API
documentation shows how references in prose can be checked against program elements (Zhong
and Su, 2013). The corresponding check for a configuration option is whether the program reads it
at all. ORPLocator identifies those read points (Dong et al., 2016), while SPEX infers constraints
from code to expose configuration problems (Xu et al., 2013).

A sample may illustrate an override, while a manual describes the effect of omitting an option.

The audit therefore distinguishes a textual mismatch, a provisional conflict and alignment with an
initialiser. The last comparison identifies where a maintainer should look first. A claim about
effective behaviour still requires the execution context.

### 2.2 What counts as conflicting evidence?

Research on knowledge conflicts distinguishes disagreements among retrieved sources from clashes
between retrieved evidence and information encoded in a model (Longpre et al., 2021; Xu et al.,
2024). A system may need to express uncertainty when several passages support competing
answers (Chen et al., 2022; Cattan et al., 2025). In a versioned manual, an apparent conflict
sometimes disappears once each passage is tied to its release. Pooling releases then creates
additional opportunities to count a historical change as an error.

Stuhlmann et al. (2026) address the closely related problem of retrieving evidence from evolving
documents. VersionRAG represents version lineage, routes requests by intent and indexes changes.

Its VersionQA-Software evaluation spans 869 questions and 882 document versions. A lineage can
identify the right revision and still leave two sources within that revision in disagreement. Our
audit examines that residual problem. The answering experiment separately measures the effect
of refusing a missing key and compares ranking with direct lookup. We do not run VersionRAG
on this corpus. Its accuracy cannot be compared directly with our decision rate, which credits
justified abstentions.

SituatedQA varies the circumstances under which an answer is valid (Zhang and Choi, 2021).

AmbigQA explores questions that admit several interpretations (Min et al., 2020). Software
releases provide a narrow case in which a missing qualifier can often be requested explicitly. Two
different Mosquitto defaults warrant asking which release the user runs. An entry that never states
a value calls for a different explanation. Document-level inference work such as ContractNLI
also separates contradictory statements from claims for which the document supplies no evidence
(Koreeda and Manning, 2021). This distinction motivates separate reference categories here, even
though the decision metric rewards declining in both cases.

### 2.3 When answering is optional

The shift from extracting a span in SQuAD to recognising unanswerable questions exposed the risk
of responding to a plausible distractor (Rajpurkar et al., 2016, 2018). The trade-off between error
and rejection has a longer history (Chow, 1970). A system can lower its error rate by declining
harder questions. Selective answering under domain shift asks whether a chosen operating point

transfers to a different collection (Kamath et al., 2020). This is why we report the number of
answers alongside their error rate and keep development and test products separate.

Recent work examines how refusal depends on missing or flawed evidence in retrieval-augmented
generation (Wen et al., 2025; Peng et al., 2025; Muhamed et al., 2026). Here, the benchmark
designer can create unanswerable questions by choosing a release in which a setting is absent. An
inventory check may then solve much of the task without ever inspecting a passage. We measure
this effect twice, first by removing those questions from the comparison and then by adding a
check to the weaker system while keeping the questions fixed.

### 2.4 Retrieval, ranking and the cost of a near match

Probabilistic term weighting (Robertson and Zaragoza, 2009), dense retrieval (Karpukhin et al.,
2020) and fusion of rankings (Cormack et al., 2009) address how to find useful passages. A
related approach ranks candidates by how likely a language model for each candidate makes the
query (Ponte and Croft, 1998; Zhai and Lafferty, 2001). For identifiers, one can estimate that
likelihood from character sequences. A closely related name will then receive a high score even if
the requested option is absent. A separate decision must determine whether to use that candidate.

Long-context experiments show that including evidence in the input need not ensure that a model
uses it effectively (Liu et al., 2024). RAGAs similarly distinguishes retrieval quality from the
quality of a generated response (Es et al., 2024). Our endpoint is narrower. We score the value
or the decision to decline and use a common reader for the primary comparison. This permits a
particularly simple control. If the setting can already be identified from the question, what would
be lost by indexing the extracted value directly?

## 3 Corpus and reference decisions

Table 1 summarises the collection. It contains 12,337 manual entries across 69 sampled releases
or release branches. OpenSSH has separate client and server manuals for the same 13 releases.

The collection covers six projects and seven manual series. A product denotes one manual series
throughout the analysis.

Table 1. Corpus inventory. Matched records link a manual entry to one file value. The last two columns
identify generated questions and assignment to the development or test set.

```text
Series                  Releases        Entries        Matched         Questions         Split
PostgreSQL                     12           3,781         2,908             1,272        Development
OpenSSH server                 13           1,194           618               211        Development
OpenSSH client                 13           1,199           269                79        Development
systemd                        12           1,573           972               419        Development
containers.conf                11             870           679              369         Test
Mosquitto                       9             865           392              187         Test
Unbound                        12           2,855         1,560              600         Test
Total                          69       12,337            7,398             3,137
```

### 3.1 Collection and split

The extraction code parses public manuals and configuration samples by release. It excludes
missing file values, unresolved build variables and entries with multiple distinct file values. For
containers.conf, it rewrites heading values into a default-value sentence. That step can turn an
option list into an apparent default.

The initial reader was designed on PostgreSQL. Early tests on OpenSSH and systemd motivated
changes in attribution, so both projects were reassigned to development. The revised reader was
then applied to three further projects. Their formatting required separate parsers. Test families
were held out for reader design, but their outputs informed the exploratory checks reported here.

### 3.2 Annotation and revision

The first pass encoded judgements by project, setting and sometimes release. Four labels changed
during development. A subsequent static audit examined all 42 rows then labelled as conflicts.

For each, we located the matching release tag, traced the initial assignment or constant and
inspected relevant conditions. We compared complete lists and architecture-specific branches
where available. Source links and file digests accompany the analysis. We did not compile each
release, test distribution patches or establish which value deployed systems use.

Two decisions changed the audit. For timeout in 0.60.0 the heading gives zero, but the paragraph
and sample give 30 seconds. The code reserves zero for an unset field and initialises the older
fallback to 30. We classified the extraction as a reading error. For runtime in 0.14.0, 0.20.0 and
0.26.0 the choice changes from runc to crun on cgroup v2. We classified those three records as
conditional. The first correction alone leaves 41 rows across 14 settings. Together they leave
38 across 13. The frozen question set contains no request for either exact setting. We kept the
original generation and scoring rules fixed to avoid changing the test after inspection.

The revised counts are 5,634 automatic agreements, 214 notation differences, 492
reading failures, 235 conditional records, 86 examples, 699 cases without a stated
value and 38 provisional conflicts. Appendix A reports the human comparison.

The supplied notebook attributes code to Anthropic Claude. The original project materials
describe AI-assisted provisional labelling. OpenAI ChatGPT was used to reconstruct the pipeline,
inspect source files, implement further controls and calculate results. The model versions for these
assistant sessions could not be verified. The replication materials preserve the classification rules,
explicit corrections and model identifiers for scored experiments.

## 4 How the system decides whether to answer

### 4.1 Claim extraction and comparison

Each reading retains the product, setting, version, extracted value and supporting sentence. The
reader applies 13 ordered patterns plus a special pattern for entries covering several settings. It
prefers statements attributed to the requested setting or to no named setting over shared and
foreign statements. It records conditions and competing values. A missing extraction is distinct
from an explicitly empty value.

The comparison function maps expressions to numbers, durations, sizes, percentages, Booleans,
text or empty values. For example, it treats one minute and 60 seconds as equivalent. It treats zero

as unit-free across numeric types and permits a bare number to match a value in base units. These
choices can conceal unit mismatches. The exact conversions and tokenisation are in values.py.

### 4.2 Evidence-Aware Scope and Abstention

Figure 1 outlines the decision procedure. EASA retrieves 50 passages using BM25 (Robertson and
Zaragoza, 2009). It requires the product and complete sequence of setting-name tokens to match.

If there is a unique setting, it links all indexed versions of that setting. An explicit version selects
that entry. A request for the latest release selects the newest sampled release of the product.

Otherwise, EASA compares readable values and drops foreign readings when alternatives exist. It
returns the newest retained reading only if all retained readings agree. Missing readings can hide
a change.

1. Parse the product, version and setting. Retrieve 50 passages and linked versions. Extract the value, unit, scope and supporting sentence.
2. Check identity. If the setting has no entry, abstain.
3. Check scope. Require coverage of the requested version or agreement across versions when unspecified. Otherwise explain the gap or version dependence.
4. Check evidence. Require a stated value and confidence p ≥ τ. Cite the sentence or explain the reason for abstaining.

Figure 1. EASA decision procedure. A missing entry, an unresolved version difference or insufficient
evidence produces a reason for abstention. The reader can run at indexing time. Claude assisted with the
diagram code.

## 5 Evaluation design

### 5.1 Question construction

Table 2 defines the six question types. Among 1,156 test questions, 561 use an identifier and
595 use its component words. The generator samples up to two eligible releases per setting
for explicit-version questions. A latest-release question requires an eligible newest release. An
unversioned question is answerable when eligible values agree and all indexed versions for the
setting are eligible. Conflicting eligible values trigger a request for a version. A gap selects a
release without the entry. A silent case selects an entry that omits a default.

The answer key uses normalised configuration values and accepts equivalent annotated forms. The
scorer also accepts the string none for a false Boolean. It scores the decision, without separately
grading the reason for an abstention. The generator excludes disputed rows as answer keys. A
setting can still appear through eligible releases even when another release is disputed.

Table 2. Scoring policy. The two groups contain 981 answerable and 175 unanswerable questions. The
stable and changed groups each require at least two eligible versions.

```text
Type          Count   Information supplied                   Expected decision
Versioned       516   Specific release                       Return its value
Latest          246   Newest release                         Return the newest value
Stable          219   No release, stable value               Return the common value
Gap             123   Entry absent in release                Decline the request
Changed          22   No release, values differ              Request a version
Silent           30   No stated default                      Decline the request
```

### 5.2 Confidence and threshold selection

A logistic model estimates whether a candidate reading is correct from 12 features covering
attribution, patterns, value type, conditions, alternatives and agreement with adjacent versions.

Five-fold cross-validation groups development examples by product and setting. The smallest
tested threshold attaining at most 2% out-of-fold error among answers was approximately 0.453.

The final model uses development candidates only.

No candidate that reached the threshold check on the test products fell below it. The threshold
changed no test decision. Development error among answers fell from 3.6% to 1.9% with the
threshold. The observed test risk exceeded the development target. The fitted operating point
provides no guarantee on new products.

## 6 Comparisons and statistical analysis

### 6.1 Retrieval controls

BM25 ranks passages with k1 = 1.2 and b = 0.75. The reranker combines heading overlap, a
version bonus and relative BM25 score. The metadata filter restricts the top 50 to the named
product and requested release, then uses heading overlap and relative score. It can select a related
setting when the target is absent. A linked baseline takes the most frequent extracted value across
versions. A second-retriever baseline requires agreement with character-based search. A conflict
baseline declines when a top-ten passage for the selected setting disagrees.

Two exploratory baselines use 256-dimensional WordLlama embeddings. Dense search uses cosine
similarity. The hybrid combines restricted lexical and dense rankings by reciprocal rank fusion with
constant 60 (Cormack et al., 2009). These are specific implementations. The dense experiment
does not represent trained neural retrievers generally.

### 6.2 An additional catalogue check

For the new control, the filter retains its output unless the question explicitly names a numeric
release and the catalogue lacks its product, release and tokenised setting name. In that case it
abstains. The lookup reads the question text and only the three key fields of the matched records.

It ignores the reference label, configuration value, answer key and question type.

This catalogue is narrower than the full manual index. The same source inventory helped generate
the benchmark, which favours lookup. The control diagnoses the benchmark’s structure. Its
performance cannot be assumed for a separate catalogue.

### 6.3 Metrics and uncertainty

Let A count answers, W wrong answers, C correct answers and D correct abstentions among N
questions. An answer to an unanswerable question counts as wrong.

Coverage = A/N,            Risk = W/A,   Decision accuracy = (C + D)/N.

Risk is undefined if A = 0. Accuracy on answerable cases uses C/981. The risk denominator
changes with the method. The primary paired contrast therefore uses decision accuracy on the
same questions.

Percentile intervals resample 295 product–setting clusters with replacement 5,000 times, keeping
each cluster’s decisions paired. The audit uses 10,000 draws from 839 clusters. The intervals
reflect variation across sampled settings conditional on these products, labels and questions. Post
hoc contrasts are descriptive.

## 7 Document disagreements

### 7.1 RQ1. What is the relevant denominator?

Of 7,398 matched records, 6,222 yielded a reading. Normalisation left 588 mismatches. Of these,
38/588 = 6.46% retained provisional conflict labels (95% cluster interval 2.43–11.82%). Six settings
appeared in at least three conflicting releases. Removing pids_limit leaves 27/577 = 4.68%.

### 7.2 Which source agrees with the code?

Among the 38 retained cases, the initialiser supported the sample in 21 and the manual in 16.

Neither list exactly matched the code in the remaining case. Counting each setting once reverses
the apparent lead. Five settings supported the sample, seven supported the manual and one
supported neither. Without pids_limit, the sample accounts for ten records and the manual for
sixteen. A policy that chooses the same source for every conflict would be sensitive to the release
schedule of just one project.

Three examples show why. In Mosquitto 1.6.10 the bridge starts with MQTT 3.1.1, consistent
with the sample. In systemd 251 the two size limits use 1 or 32 GiB depending on architecture,
consistent with the manual and inconsistent with the sample’s 2G. In containers.conf 0.60.0
the JSON runtime list includes ocijail and omits crun-vm. The sample omits both, while the
manual includes only the latter. The full list comparison exposes a discrepancy that the truncated
extraction alone cannot resolve.

These counts describe initial values. For example, PidsLimit() in 0.60.0 returns zero for certain
rootless configurations. A commented sample line is evidence about presentation, not proof of a
runtime error. Figure A.1 gives the release register. A separate check of the successor manual and
initialiser at commit 8f33576 found the same 1024 versus 2048 difference. This check is outside
the counts.

For comparison, pairing configuration values from different releases of the same setting produces
35,182 additional pairs and 1,285 differences. A different release falls outside the same-release
definition. Pooling these with the within-release mismatches gives 38/1,873 = 2.03% (0.76–3.75%).

This describes the mixture of comparisons. It is sensitive to the number of releases because r
releases yield r(r − 1)/2 historical pairs. It cannot estimate the prevalence of documentation
errors generally.

### 7.3 RQ2. Which checks remove alerts?

Table 3 counts alerts after grouping repeated records.

Table 3. Revised provisional labels among 874 distinct audit records. A record groups the same product,
setting, file value, extracted text and annotation across releases.

```text
Rule                                    Alerts            Labelled contradictions               Precision
Compare surface text                      252                                  13                   5.2%
Normalise values                          105                                  13                  12.4%
Also check reader signals                  73                                  11                  15.1%
```

The surface check ignores case, surrounding whitespace and outer quotation marks. Normalisation
removes 147 alerts without losing a provisionally labelled conflict. Requiring direct or generic
attribution, no condition and no alternative value removes another 32, including two labelled
contradictions. Deduplication retains the first occurrence per audit record, so changes in the
reader signals across releases can affect this count.

Removing the label from the grouping key gives 872 tuples. Two truncated list readings each
conceal different full lists in different releases. Retaining their distinct labels preserves those cases
but makes this an annotation-dependent count of review items. The audit cannot estimate recall
because unflagged records were not exhaustively checked.

## 8 Selective answering results

### 8.1 RQ3. The full comparison

Table 4 compares decisions on the test set. EASA issued 894 answers. Of these, 866 were correct
and 28 were wrong, yielding 3.13% selective risk (95% cluster interval 1.28–5.33%). It declined
174 of 175 unanswerable questions and 88 of 981 answerable ones. Together, the 866 correct
answers and 174 correct abstentions give 1,040 correct decisions out of 1,156 (89.97%, interval
86.44–93.21%).

The original metadata filter issued 1,024 answers, including 165 errors. Its 859 correct answers
and 48 correct abstentions yield 907 correct decisions. Among all questions, 133 were correct
only under EASA and none only under this filter. This difference of 11.51 percentage points
(9.99–13.01) includes just seven additional correct answers on answerable questions.

### 8.2 Where the errors remain

EASA gave 21 wrong answers among 315 issued on containers.conf, seven among 439 on Unbound
and zero among 140 on Mosquitto. All 28 errors came from nine settings. An option list treated
as a default, a truncated array and a reference to another setting read as a literal all survived the
identity check. A reader that truncates two different lists to the same prefix can also conceal a
genuine change.

Of the 88 unnecessary abstentions, 81 followed a missing reading and seven followed a failed match.

The large difference in counts suggests testing additional extraction patterns before increasing
retrieval depth.

Table 4. Test performance in percent. Risk is the share of issued answers that were wrong. Correct uses
the 981 answerable cases. Declined uses the 175 unanswerable cases. The last column scores all questions.

The guarded filter and direct lookup are exploratory.

```text
Method                         Coverage             Risk        Correct           Declined               Decisions

Dense                               89.8            48.7           54.3               17.1                    48.7
Hybrid filter                       88.1            33.6           69.0               20.6                    61.7
BM25                                87.6            25.5           77.0               24.0                    68.9
Second retriever                    66.5            10.3           70.3               74.3                    70.9
Conflict check                      82.4            14.8           82.7               37.1                    75.8
Linked majority                     88.8            18.8           84.9               26.3                    76.0
Reranker                            88.5            16.7           86.9               27.4                    77.9
Metadata filter                     88.6            16.1           87.6               27.4                    78.5

Filter + catalogue                  79.5             6.5           87.6               87.4                    87.5
EASA                                77.3             3.1           88.3               99.4                    90.0
Direct lookup                       77.8             3.1           88.8               99.4                    90.4
```

## 9 How much does a catalogue explain?

Table 5. Correct decisions by question type. Gain is the number of additional correct decisions under
EASA compared with the original metadata filter.

```text
Type                  Questions            Filter          Filter + catalogue          EASA                  Gain

Versioned                    516             450                           450               456                 6
Latest                       246             216                           216               216                 0
Stable                       219             193                           193               194                 1
Gap                          123              18                           123               123               105
Changed                       22               0                             0                21                21
Silent                        30              30                            30                30                 0

Total                      1,156             907                          1,012         1,040                  133
```

Table 5 separates the gains by request type. Figure 2 shows how the paired differences change
with the comparator. The new check vetoed exactly 123 requests, all gaps. Eighteen were already
declined. Removing the other 105 incorrect answers left 919 answers and 60 errors. Thus catalogue
membership accounted for 105/133 = 78.9% of the original decision gain. Of the remaining 28
decisions, 21 concern changed values and seven concern answerable cases. A separate comparison
dropping all gap questions retains a 2.71 point advantage on 1,033 questions.

### 9.1 Does the result depend on one project?

The test set gives Unbound 600 of 1,156 questions. We therefore repeated the comparison within
each project (Table B.2). Adding the catalogue check recovered 11 of 17 gains on Mosquitto, 48 of
60 on Unbound and 46 of 56 on containers.conf. EASA improved on the guarded filter in all
three projects. Direct lookup tied EASA on two and gained all five additional correct decisions on
Unbound.

| Comparison | Difference (percentage points) | 95% interval |
|---|---:|---:|
| All questions | 11.51 | 9.99 to 13.01 |
| Without gaps | 2.71 | 1.61 to 3.94 |
| Answerable only | 0.71 | 0.10 to 1.57 |
| All vs guarded filter | 2.42 | 1.44 to 3.53 |

Figure 2. Paired differences in decision accuracy with 95% cluster intervals. The first three rows compare
EASA with the original filter. The final row changes the comparator while keeping all questions. ChatGPT
assisted with the plotting code.

Giving each project equal weight changes the estimated advantage of direct lookup over EASA
from 0.43 to 0.28 percentage points. Omitting Unbound leaves a tie at 515 correct decisions in
556 questions. These descriptive checks show how strongly the ranking depends on the project
mix. Three projects are too few to estimate how often lookup would outperform EASA on a new
product.

### 9.2 Sensitivity to an incomplete catalogue

Suppose every present key has omission probability d, with no spurious insertions and fixed filter
outputs. Among explicit-version questions, 450 correct answers would be lost if their keys vanished.

All silent questions were already declined. By linearity of expectation, the guarded filter would
make 1,012 − 450d correct decisions. At 10% omission this gives 967. The gain over the original
907 disappears at d = 105/450, about 23.3%. This is a conditional calculation. Its assumptions
may fail in deployment.

## 10 Does ranked retrieval add value?

The guarded filter still retrieves passages. A stricter test removes ranking altogether. For this post
hoc control, we built a dictionary from the matched inventory using only product, release, setting
name and the stored manual reading. No configuration values, reference labels, question types
or previous decisions enter the predictions. The inventory itself remains linked to benchmark
construction.

Can the lookup parser accept real question titles? We passed 20 independently posted
titles to the same lookup function, preserving their wording after HTML decoding. It marked
all 20 as unparsed. The parser requires the literal question frame used by the generator. Even a
request about the default gamma value for SVC falls outside that syntax. This is a format check
on a mixed set of intents and products (Appendix B). It provides no ground truth for scoring
answers. It does show that the 1,045 successful decisions assume an input format that the external
titles did not supply.

### 10.1 Direct lookup

The parser extracts the setting and the product clause from the original question template. Names
are split into tokens. An explicit release selects one key. A latest request selects the greatest
numeric version tuple for that product. An unspecified release requires agreement among all
available readings for the key. The comparator declines when the key is absent, no reading exists
or readings disagree. It uses neither a learned confidence score nor passage rankings.

The lookup program predicts before it reconstructs the answer key. It reconstructs the accepted
typed values from the matched records and checks that each answerable question’s stored reference
is represented. EASA decisions come from the original export.

Table 6. Paired decisions on the 1,156 original questions. Counts describe correctness under the benchmark
policy. Agreement on correctness need not mean identical output text.

```text
                              Lookup correct               Lookup incorrect               Total
EASA correct                            1,040                             0               1,040
EASA incorrect                              5                           111                 116
Total                                   1,045                           111               1,156
```

Lookup issued 899 answers and made 28 errors. The difference in decision accuracy for EASA
minus lookup was −0.43 percentage points (95% cluster interval −1.25 to 0.00). Only two settings
contributed to the difference. These data cannot establish superiority or equivalence.

### 10.2 Tracing the five differences

Four questions named use-systemd in Unbound. The original parser selects the longest product
string anywhere in the question. The names systemd and Unbound both have seven characters.

Index order breaks the tie in favour of systemd. Imposing this product check on lookup reduces
its score to 1,041. That diagnostic alone does not establish what would happen if we repaired
EASA, because it still searches only 50 passages.

We therefore reconstructed the retrieval pipeline and changed only the parser to identify the
product from the final clause. With the original confidence model and version checks, three
additional answers were correct (1,043 decisions). For the latest-release query about use-systemd,
the highest-scoring passage for the intended setting had rank 71. For log-replies, the best such
passage had rank 52. Rank here is one plus the number of strictly higher scores. Neither setting
could enter its respective top 50 even with favourable tie breaking.

We then replaced the top-50 candidate list with all indexed passages for the parsed product and
setting. This recovered both remaining answers and yielded the same correctness indicator as
direct lookup on all 1,156 questions. This is a post hoc explanation. The changes were designed
after examining the test results. It locates the five disagreements without changing the original
results.

## 11 Robustness and failure analysis

### 11.1 RQ4. Wording and spelling

The original experiment used four templates to generate one alternative phrasing per question.

A new parser was adjusted after test inspection because the word default could also identify a
setting. This is an exploratory stress test. It does not demonstrate robustness to natural language
in general.

Table 7. Recorded perturbation results on the same 1,156 questions. Coverage, selective risk and decision
accuracy are percentages.

```text
Questions                     Method               Coverage                    Risk                Decision accuracy
Original                      Filter                    88.6                    16.1                             78.5
                              EASA                      77.3                     3.1                             90.0
Rephrased                     Filter                    87.2                    15.1                             79.3
                              EASA                      77.1                     3.1                             89.7
Misspelled                    Filter                    84.3                    40.7                             54.8
                              EASA                       3.3                    92.1                             15.1
```

Table 7 shows the effect of rephrasing and spelling changes. The misspelling test perturbs
the setting mention. A shorter valid name can survive inside a damaged identifier. Of the
38 answers EASA issued, only three were correct. A system that always declined would score
175/1,156 = 15.14% on decisions, almost exactly the observed score. A practical interface should
request confirmation before substituting a near match.

### 11.2 Missing version metadata

The masking experiment in Figure 3 reuses retrieved candidates and hides version stamps at
decision time. Its filter scores headings differently, so the zero-loss starting risk is 16.7%. With
75% of stamps hidden, EASA answered 28.5% of requests on average and its decision accuracy fell
to 42.7%. Its low risk concealed a large reduction in useful answers.

**Figure 3, text summary.** The experiment measured coverage and errors among issued answers at 0%, 10%, 25%, 50% and 75% missing version labels. Each level used five masks with fixed rankings. At 75% masking EASA covered only 28.5% of requests. ChatGPT assisted with the original plot.

## 12 Which identifiers can a system recover?

### 12.1 Two statistical language models

The five differences on clean questions leave open a practical reason for ranking. A user might
remember the option approximately. To isolate name recovery, we fitted two query-likelihood
models to the tokenised setting names in each product catalogue. Each name is a short document.

The models use counts of overlapping character trigrams after adding two boundary markers at
each end. Let c(t, k) count trigram t in key k, let nk count all trigrams in that key and let pC (t)
be its relative frequency across the product’s keys. Following the smoothing approach of Zhai and
Lafferty (2001), the two estimates are

(1) `pD(t | k) = [c(t, k) + 100 pC(t)] / (n_k + 100)`

(2) `pJ(t | k) = 0.8 c(t, k) / n_k + 0.2 pC(t)`

Each model selects the key maximising the sum of query trigram log probabilities, including
repetitions. We omit trigrams absent from the product vocabulary and break ties lexicographically.

The smoothing constants were fixed for this exploratory comparison. Both models then apply the
same release and consensus rules as direct lookup. Neither generates prose. Both choose a name
even when all candidates are poor.

A fourth method accepts an exact key first. Otherwise, it swaps each pair of adjacent unequal
letters in turn and accepts a correction only when exactly one candidate exists. Transposition is
one of several possible single-edit errors (Damerau, 1964). The original misspelling generator uses
precisely that operation. The rule therefore benefits from knowing the error mechanism.

Table 8. Name matching with the stored manual readings. Each column group uses 1,156 questions.

Correct includes appropriate refusals. Errors count wrong answers issued.

```text
                                           Original                                Swapped letters
Method                      Issued          Errors        Correct        Issued        Errors          Correct
Exact lookup                   899              28          1,045              0            0              175
One-swap correction            899              28          1,045            899           28            1,045
Dirichlet                      899              28          1,045            902           53            1,020
Jelinek–Mercer                 899              28          1,045            902           50            1,023
JM + FLAN check                419              14            580            217           11              379
EASA (original)                894              28          1,040             38           35              174
```

### 12.2 Response to a known error

All four dictionary-based methods produced the same typed outputs on the original questions
(Table 8). After transposition, exact lookup declined every request. The correction rule restored
the original score. Jelinek–Mercer smoothing recovered 848 more correct decisions than exact
lookup, a difference of 73.36 percentage points (95% paired setting interval 69.41–76.96). It also
issued 50 wrong answers. The corresponding Dirichlet difference was 73.10 points (69.22–76.72).

Both models answered two of the 123 gap questions incorrectly. An interface could present a
proposed correction and seek confirmation before supplying the value.

### 12.3 A neural check on candidate names

We also evaluated an instruction-tuned encoder–decoder model, FLAN-T5-small (Chung et al.,
2024), in a separate, exploratory comparison. The Jelinek–Mercer (JM) model first selected a
candidate. If the release and consensus rules returned a reading, FLAN received the normalised
requested name and candidate name. It was asked whether they referred to the same setting,
allowing a minor spelling mistake. A negative response suppressed the answer. The model saw
neither the answer key nor the product manual in this test. The experiment concerns the decision
to accept an identifier match.

On clean questions the neural check reduced wrong answers from 28 to 14, but also reduced correct
answers from 871 to 405. The resulting 580 correct decisions include 175 correct refusals. On
swapped names it issued 217 answers, including 11 errors (Table 8). An evaluation based only on
the count of wrong answers would favour this check while overlooking the loss of useful responses.

We repeated the same acceptance test on the original 1,156 requests using two SmolLM2-Instruct
checkpoints. Of 899 candidates, 244 distinct name-pair prompts required inference. We reused the
decision for identical prompts and preserved all 257 upstream abstentions. The 135M checkpoint
accepted 578 candidates, of which 28 were wrong. It made 724 correct decisions including
abstentions. The 360M checkpoint rejected every candidate. Its 175 correct abstentions equal the
score of always refusing. Both models compared only the lowercase tokens for yes and no. The
complete rejection pattern warrants testing other prompt and label formats before interpreting
these scores as evidence about model capacity. These are checks on JM candidates, not end-to-end
generative systems.

### 12.4 A separately collected set of software defaults

To check how much the correction depends on the spelling generator, we constructed a new corpus
after the original analysis. We enumerated 208 estimator classes in scikit-learn 1.8.0 (Pedregosa
et al., 2011). The extractor reads the parameter section of the class documentation and retains
headers ending in an explicit Boolean default where the constructor signature also supplies a
Boolean. The text supplies the indexed value. The Python signature supplies the reference value.

All 333 eligible pairs agreed. The pairs span 149 classes but only 83 distinct parameter names.

Fifty classes have a single indexed candidate, so a forced choice there requires no ranking skill.

For each parameter we retained its name and swapped the first adjacent pair of unequal letters.

A corrupted name that was already a local parameter would have been excluded. For a negative
request, we selected the most similar eligible name from another class that was absent from both
local headers and the signature. Similarity used Python’s SequenceMatcher ratio with alphabetical
tie breaking. Removing repeated negatives within each class left 326 absent names. An answer
earned credit only if it identified the intended parameter and its Boolean value. This guards
against getting credit for another option that happens to share the same value.

Table 9 exposes a dependence on the choice of errors. Correction gained 33.57 percentage points
over exact lookup (95% interval 33.41–33.75, 5,000 paired class resamples). The narrow interval
reflects the near-fixed mixture of generated examples per class. In a separate sensitivity test, we
removed the first letter instead. The correction rule declined all 333 requests. Both smoothed
models recovered every deleted name, yet both selected a wrong option for every absent-name
request in the primary comparison. Ranking and deciding whether a setting exists require separate
tests.

Table 9. Correct decisions on the separate scikit-learn collection. The first three conditions form the
992-request comparison. Deletions were added after inspection and are excluded from the total.

```text
Method                         Clean          Swap           Absent           Total           Deletion
                                 333           333              326            992                 333
Exact lookup                      333             0              326            659                  0
One-swap correction               333           333              326            992                  0
Dirichlet                         333           333                0            666                333
Jelinek–Mercer                    333           333                0            666                333
```

A simple control clarifies the apparent gap between methods. A ranker that always selects the
alphabetically first parameter within a class would get 149 of 333 clean names right, one per class.

For the two fitted models, applying an exact-membership check before ranking would reject every
absent name and every corrupted name in this set. The result would reproduce exact lookup. The
choice of when to reject therefore determines much of what this experiment measures.

In a second neural test, the model received a class name, its eligible parameter names and their
documented Boolean values in alphabetical order. It selected true, false or unknown for the
requested name. With credit for the value alone, it made 294 correct decisions in 992 requests.

It answered correctly on 153 clean cases and 136 swaps, and declined five absent names. Exact
lookup, one-swap correction and both statistical models retained their Table 9 totals under this
more permissive scoring rule. FLAN returned the correct value on 149 of the 333 deletions. These
value-only results do not establish that it identified the right parameter.

### 12.5 A matched pilot on Boolean values

We selected 30 requests per condition by sorting the SHA-256 digests of their UTF-8 prompts
within each group. On these same 90 requests, FLAN-T5-small and SmolLM2-135M-Instruct
each made 26 correct decisions. SmolLM2-360M-Instruct made 22. Neither SmolLM2 checkpoint
selected unknown on any of the 30 absent names. The smaller checkpoint returned true 88 times,
although just 27 targets were true. Always returning false would have scored 33. Exact lookup
scored 60 and the matched swap rule scored 90. These are constrained next-token decisions with
value-only credit, not free-form answers. The sample, prompt and two checkpoints from one family
cannot support general claims about large language models.

These results concern a restricted name-matching component. Classes share parameter conventions,
documentation and implementation can have a common author, and every request is generated.

This collection supplies a new software source and a mechanically checked reference. It does not
independently validate the original contradiction labels or test the full multi-release system.

## 13 Discussion

### 13.1 What the comparison establishes

The choice of source and the choice of setting are separate decisions. The source audit suggests
that release-specific code can distinguish a compatibility sentinel from an effective fallback. The
question experiment shows how much can be gained simply by rejecting requests outside the
catalogue. Since disputed rows were excluded from ordinary answer scoring, the second experiment
cannot establish that EASA resolves the first problem.

Most of the measured advantage concerns questions that can be rejected by a structural check.

This finding suggests a practical order of operations. First, establish that the requested record
exists and the identifier is unambiguous. Next, compare versions where the request leaves the
release open. Finally, inspect whether the retrieved sentence states a default. Each check addresses
a different error.

The original component tests support this interpretation. Removing version scope raised selective
risk from 3.1% to 16.4%. Removing exact setting matching raised it to 15.4%. Removing the
confidence threshold, links to other versions or the cross-version normalisation step individually
left the reported test metrics unchanged. The normalisation test still compares typed readings. It
does not remove the reader’s earlier conversion of raw text.

The distinction between decisions and reasons matters. In the pilot inspection, three of 21
successful abstentions on changed values followed misreadings. A correct refusal can therefore
hide a faulty explanation. Future evaluations should score the cited evidence and the explanation
separately from the decision.

### 13.2 Threats to validity

Reference dependence. Configuration files include samples, and the same project can maintain
both sources. The labels are provisional, many apparent agreements were accepted automatically
and two truncated lists required context-dependent corrections. First-pass annotation errors can
affect both the conflict count and the questions selected.

Benchmark construction. The question generator and catalogue derive from related inventories.

Only 22 test questions concern changes between releases. The test uses generated language with
an explicit product name. The observed mixture of cases need not match live traffic. Only three
product families contribute to test performance. Setting-level intervals cannot quantify uncertainty
about new families.

What was evaluated. The primary reader relies on regular expressions and attribution rules.

The added neural tests cover one quantised model and two fixed prompts. Their results are
sensitive to tokenisation and prompt wording. Synthetic contracts in the original pilot use the
same precedence logic as their generator, so their scores are excluded from the evidence for
generalisation.

## 14 Conclusion

Initial values aligned with different sources for different settings. The sample led by release count,
but the manual led by distinct setting. This reversal makes a global source preference difficult to
defend. A useful answer should identify the setting and release, distinguish initialisation from
effective behaviour and disclose unresolved disagreement.

For a question that names a setting and release, a direct index of manual readings is a strong
first control. The catalogue check alone recovered 105 of 133 additional correct decisions over
a metadata filter. Direct lookup made five more correct decisions than EASA. Correcting the
parser recovered three. Removing the candidate cutoff after that correction recovered two more.

Neither passage ranking nor a confidence threshold demonstrated an advantage over lookup on
these templates.

The spelling experiments suggest a different role for ranking. It can nominate a plausible
correction when exact matching fails. The absent-name cases show why acting on that suggestion
automatically can be costly. An evaluation on independently written requests should measure
how often users can confirm the intended setting and how often asking for clarification prevents a
wrong answer.

## CRediT authorship contribution statement

Muhammad Abdullah Ahmad conceived the study, framed the research questions, designed
the methodology and wrote the original draft.

## Funding

The author funded this work personally. No external funding supported the study.

## Declaration of competing interest

The author reports employment at SharpKids.pk, where he has worked on a document-based
question answering system. This study uses public software documentation and no company or
customer data.

## Ethics

One volunteer rated software documentation. Only aggregate counts are reported.

The volunteer ratings did not determine benchmark scores. The external question
index contains links and paraphrases without account identifiers.

## Data availability

The EASA repository (https://github.com/abdullah-aiml/EASA) provides the replication materials for the primary source audit and lookup comparison. The scripts retrieve upstream files,
verify snapshot digests and apply the four contextual corrections. The full historical archive,
volunteer materials and third-party manuals are excluded. Appendix B distinguishes reconstructed
and archived results. A documentation issue reports the pids_limit discrepancy to maintainers.

Filing the issue supplies no independent confirmation.

## A Conflict register and validation protocol

Figure A.1 records the disposition of the original 42 flags. Table A.1 gives the independent reading
rules.

```text
Setting                                Code matches   N    Releases (containers.conf omits 0. prefix)
allow_duplicate_messages               sample          5   1.4.9, 1.4.15, 1.5, 1.6, 1.6.10
bridge_protocol_version                sample          3   1.5, 1.6, 1.6.10
CheckHostIP                            manual          4   8.5, 8.8, 9.0, 9.3
Protocol                               manual          2   6.6, 7.0
http_proxy                             manual          3   14.0, 20.0, 26.0
pids_limit                             sample         11   14.0, 20.0, 26.0, 33.0, 38.0, 42.0, 46.0, 49.0, 53.0, 57.0, 60.0
runtime                                conditional     3   14.0, 20.0, 26.0
runtime_supports_json                  neither         1   60.0
runtime_supports_nocgroups             sample          1   60.0
timeout                                agreement       1   60.0
ExternalSizeMax                        manual          1   251
HibernateDelaySec                      manual          4   243, 246, 249, 251
ProcessSizeMax                         manual          1   251
SleepOperation                         manual          1   257
SuspendEstimationSec                   sample          1   253
```

Figure A.1. Comparison with tagged code for all original flags. Agreement and conditional rows are
excluded from the revised conflict count. For container releases, 14.0 denotes 0.14.0. The register records
initialisation rather than observed runtime behaviour.

### A.1 Human review

The review sheet contained 105 distinct alerts and 60 sampled agreements. One
reviewer returned 165 decisions, marking 164 as agreement and one as
contradiction. No notes accompanied the decisions. We cannot verify independent
blinding or establish how consistently the reviewer applied the five categories.

Table A.1. Decision categories for the human review.

```text
Label               Decision rule
Contradiction       Both sources state incompatible defaults under overlapping conditions.
Agreement           The full text supports the file value, allowing equivalent notation and reader errors.
Conditional         A platform, build or installation condition could reconcile the values.
Example             The file shows an illustrative value or placeholder.
No value            The manual does not supply a default.
```

Against the revised study key, 122 of 165 decisions matched (73.94%). Expected
agreement from label frequencies was 74.14% (Cohen’s κ = −0.0078). The reviewer
marked all 13 keyed conflicts as agreements. The only contradiction fell among 123
keyed agreements. The other 29 cases comprised 11 conditional, 16 example and two
unspecified records. These results do not validate the key. A further audit flagged nine
possible revisions, including JournalSizeMax in systemd 251. We retain the frozen key for
reproducibility.

## B Replication details

### B.1 Repositories and releases

Table B.1 lists the six original sources. The release inventory in results/inventory.csv lists the
product, version and matched count. The original archive contains 337 files saved on 28 December
2026. Of these, 313 came from release tags and 24 from moving PostgreSQL branches. We
compared the path, byte count and SHA-256 digest of each archived file with the supplied manifest
and matched all 337 digests against a separate recovery. All eleven CSV inputs in the original
supplement also matched the analysis copies byte for byte. This check establishes input identity.

It cannot establish whether the original judgements were correct. PostgreSQL uses moving stable
branches. Without preserved commit identifiers, a later download may differ.

Table B.1. Source repositories and sampled endpoints. 

Endpoints do not imply continuous coverage.

```text
Repository                                                                                 First     Last
postgres/postgres                                                                          9.4       18
openssh/openssh-portable                                                                   6.6       9.9
systemd/systemd                                                                            219       257
containers/common                                                                          0.14.0    0.60.0
eclipse/mosquitto                                                                          1.4.9     2.0.20
NLnetLabs/unbound                                                                          1.6.0     1.22.0
```

Table B.2. Correct decisions by test product. Gaps count requests for settings absent from the specified
release. Guard adds the catalogue check to the metadata filter.

```text
Product                   Questions         Gaps       Filter       Guard         EASA              Lookup
Mosquitto                       187           16         150           161           167               167
Unbound                         600           61         465           513           525               530
containers.conf                 369           46         292           338           348               348
Total                         1,156          123         907         1,012         1,040             1,045
```

### B.2 Offline audit

Run python audit.py, python lookup.py and python register.py after fetching source traces.

These scripts reconstruct the counts and intervals, generate dictionary predictions and draw
the source register. The audit used Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.10.8. The
bootstrap seeds are 1 for questions and 2 for document comparisons. The original generator used
seed 20261228, the five metadata masks used seeds 100 to 104, and the question perturbations
used seed 11.

### B.3 Scope of reproduction

The offline audit reuses the original system’s exported correctness flags. The lookup and language-model programs recompute their predictions from question text and stored readings. The primary
replication package uses extension.py for the original-name comparison. Run the companion
version with --external-only for Table 9. The script rebuilds each new parameter record from

local scikit-learn documentation and signatures. The extension uses seed 29 for bootstrap draws.

A second route, rebuild.py, reconstructs the primary pipeline from manual and configuration
sources. Of 466 paths probed, 337 returned files. The other 129 were alternative systemd paths
that returned HTTP 404. The reconstruction recovered 12,337 manual entries and reproduced
every field of the 7,398 matched records. It also reproduced every EASA test answer, reason and
correctness indicator. Repeating the pipeline with the original numerical library versions (NumPy
2.5.3, SciPy 1.18.1, pandas 3.0.5 and scikit-learn 1.9.1) recovered the development threshold of
0.4533 and all EASA development decisions as well. Python remained at 3.12.16. Across all
methods and splits, 63 cells still differed in the question export under those library versions. The
archived metadata filter and the reconstruction agreed on all test decisions even though two
returned values differed in the audit environment. Four other lexical controls differed on two
to four test correctness indicators each. The original exports remain the basis of Table 4. The
accompanying comparison distinguishes changes in output text from changes in score. The input
files match byte for byte, so changed source documents cannot explain these differences. We have
not isolated their computational cause. The dense, hybrid and masking results remain archived
measurements.

### B.4 Neural inference

We used the quantised encoder and decoder from Xenova/flan-t5-small, with ONNX Runtime
1.23.2 on CPU, one inference thread and batch size one. The script neural.py pins the revision and
checks the three file digests. It stores every prompt, allowed-token logits and decision. Starting
with decoder token 0, it selects the largest first-step logit among the lowercase single-token choices
yes and no for the identifier test or true, false and unknown for the value test. Repeated identical
prompts reuse their first result. These are constrained choices, with no sampling or free-text
generation. The same prompts were used throughout each test without tuning. The SmolLM2
runs use the HuggingFaceTB 135M and 360M Instruct checkpoints in Q4 ONNX format, with
three CPU threads and one user turn. We compare the raw logits of the permitted single-token
labels at the first assistant position. The replication files pin the revisions, tokenizers, prompt
wrappers and file digests.

### B.5 Further checks

The original depth sweep found the target product and setting in 84.0% of first-ranked results and
99.6% of top-50 lists on answerable questions. This check ignored the release. A stronger replication
should export the retrieved record identifier, selected version, typed prediction, abstention flag and
evidence span for every method, including dense retrieval. The next test set should be collected
after all analysis choices are frozen.

### B.6 Screening independent questions

An exploratory search for the word default on Stack Overflow, Server Fault and Database
Administrators yielded a purposive list of 20 posts dated before 2026. Several ask how to change a
setting or why it exists. Treating these as requests for a Boolean or an exact value would change
their intent. The index records original links and AI-written screening paraphrases. The parser
received the original titles, not the paraphrases. The replication script records a digest for each
title so that edits can be detected. No answers were verified and no accuracy estimate uses these
posts. The titles were selected for topical relevance after inspection and do not represent a random

sample of support requests. A future test should freeze the scope before selection, retain the
original wording, document exclusions and have independent readers verify the release, answer
and supporting passage.

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

Muhammad Abdullah Ahmad wrote the original manuscript. The original notebook
credits Anthropic Claude for code. OpenAI ChatGPT assisted with code, analysis,
figures, source checks and revision. The author is responsible for interpretation
and the published text. No AI output counts as a human rating.

## References

- Arie Cattan, Alon Jacovi, Ori Ram, Jonathan Herzig, Roee Aharoni, Sasha Goldshtein, Eran Ofek, Idan Szpektor, and Avi Caciularu. DRAGged into conflicts: Detecting and addressing conflicting sources in search-augmented LLMs. arXiv preprint arXiv:2506.08500, 2025. doi 10.48550/arXiv.2506.08500.

- Hung-Ting Chen, Michael Zhang, and Eunsol Choi. Rich knowledge sources bring complex knowledge conflicts: Recalibrating models to reflect conflicting evidence. In Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing, pages 2292–2307, 2022. doi 10.18653/v1/2022.emnlp-main.146.

- C. Chow. On optimum recognition error and reject tradeoff. IEEE Trans. Inf. Theory, 16(1):41–46, 1970. doi 10.1109/tit.1970.1054406.

- Hyung Won Chung, Le Hou, Shayne Longpre, Barret Zoph, Yi Tay, William Fedus, Yunxuan Li, Xuezhi Wang, Mostafa Dehghani, Siddhartha Brahma, Albert Webson, Shixiang Shane Gu, Zhuyun Dai, Mirac Suzgun, Xinyun Chen, Aakanksha Chowdhery, Alex Castro-Ros, Marie Pellat, Kevin Robinson, Dasha Valter, Sharan Narang, Gaurav Mishra, Adams Yu, Vincent Zhao, Yanping Huang, Andrew Dai, Hongkun Yu, Slav Petrov, Ed H. Chi, Jeff Dean, Jacob Devlin, Adam Roberts, Denny Zhou, Quoc V. Le, and Jason Wei. Scaling instruction-finetuned language models. J. Mach. Learn. Res., 25(70):1–53, 2024. URL https://jmlr.org/papers/v25/23-0870.html.

- Jacob Cohen. A coefficient of agreement for nominal scales. Educ. Psychol. Meas., 20(1):37–46, 1960. doi 10.1177/001316446002000104.

- Gordon V. Cormack, Charles L A Clarke, and Stefan Buettcher. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. In Proceedings of the 32nd international ACM SIGIR conference on Research and development in information retrieval, pages 758–759, 2009. doi 10.1145/1571941.1572114.

- Fred J. Damerau. A technique for computer detection and correction of spelling errors. Commun. ACM, 7 (3):171–176, 1964. doi 10.1145/363958.363994.

- Zhen Dong, Artur Andrzejak, David Lo, and Diego Costa. ORPLocator: Identifying read points of configuration options via static analysis. In IEEE 27th International Symposium on Software Reliability Engineering, pages 185–195, 2016. doi 10.1109/ISSRE.2016.37. URL https://zhendong2050.github.io/res/ORPLocator_ISSRE_2016.pdf.

- Shahul Es, Jithin James, Luis Espinosa Anke, and Steven Schockaert. RAGAs: Automated evaluation of retrieval augmented generation. In Proceedings of the 18th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations, pages 150–158, 2024. doi 10.18653/v1/2024.eacl-demo.16.

- Amita Kamath, Robin Jia, and Percy Liang. Selective question answering under domain shift. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pages 5684–5696, 2020. doi 10.18653/v1/2020.acl-main.503.

- Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, and Wen-tau Yih. Dense passage retrieval for open-domain question answering. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 6769–6781, 2020. doi 10.18653/v1/2020.emnlp-main.550.

- Yuta Koreeda and Christopher Manning. ContractNLI: A dataset for document-level natural language inference for contracts. In Findings of the Association for Computational Linguistics: EMNLP 2021, pages 1907–1919, 2021. doi 10.18653/v1/2021.findings-emnlp.164.

- Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, and Percy Liang. Lost in the middle: How language models use long contexts. Trans. Assoc. Comput. Linguist., 12: 157–173, 2024. doi 10.1162/tacl_a_00638.

- Shayne Longpre, Kartik Perisetla, Anthony Chen, Nikhil Ramesh, Chris DuBois, and Sameer Singh. Entity-based knowledge conflicts in question answering. In Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing, pages 7052–7063, 2021. doi 10.18653/v1/2021.emnlp-main.565.

- Sewon Min, Julian Michael, Hannaneh Hajishirzi, and Luke Zettlemoyer. AmbigQA: Answering ambiguous open-domain questions. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pages 5783–5797, 2020. doi 10.18653/v1/2020.emnlp-main.466.

- Aashiq Muhamed, Leonardo F. R. Ribeiro, Markus Dreyer, Virginia Smith, and Mona T. Diab. RefusalBench: Generative evaluation of selective refusal in grounded language models. In Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (Volume 1: Long Papers), pages 6811–6856, 2026. doi 10.18653/v1/2026.eacl-long.321.

- Fabian Pedregosa, Gaël Varoquaux, Alexandre Gramfort, Vincent Michel, Bertrand Thirion, Olivier Grisel, Mathieu Blondel, Peter Prettenhofer, Ron Weiss, Vincent Dubourg, Jake Vanderplas, Alexandre Passos, David Cournapeau, Matthieu Brucher, Matthieu Perrot, and Édouard Duchesnay. Scikit-learn: Machine learning in Python. J. Mach. Learn. Res., 12(85):2825–2830, 2011. URL https://www.jmlr.org/papers/v12/pedregosa11a.html.

- Xiangyu Peng, Prafulla Kumar Choubey, Caiming Xiong, and Chien-Sheng Wu. Unanswerability evaluation for retrieval augmented generation. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 8452–8472, 2025. doi 10.18653/v1/2025.acl-long.415.

- Jay M. Ponte and W. Bruce Croft. A language modeling approach to information retrieval. In Proceedings of the 21st Annual International ACM SIGIR Conference on Research and Development in Information Retrieval, pages 275–281, 1998. doi 10.1145/290941.291008.

- Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. SQuAD: 100,000+ questions for machine comprehension of text. In Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing, pages 2383–2392, 2016. doi 10.18653/v1/D16-1264.

- Pranav Rajpurkar, Robin Jia, and Percy Liang. Know what you don’t know: Unanswerable questions for SQuAD. In Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers), pages 784–789, 2018. doi 10.18653/v1/p18-2124.

- Stephen Robertson and Hugo Zaragoza. The probabilistic relevance framework: BM25 and beyond. Found. Trends Inf. Retr., 4(1-2):1–174, 2009. doi 10.1561/1500000019.

- Linus Stuhlmann, Kajaluxan Mathitharan, Daniel Huwiler, Kurt Stockinger, and Jonathan Fürst. VersionRAG: Version-aware retrieval-augmented generation for evolving documents. arXiv:2510.08109v2, revised 27 November 2026. URL https://arxiv.org/abs/2510.08109v2.

- Lin Tan, Ding Yuan, Gopal Krishna, and Yuanyuan Zhou. /*iComment: Bugs or bad comments?*/. In Proceedings of twenty-first ACM SIGOPS symposium on Operating systems principles, pages 145–158, 2007. doi 10.1145/1294261.1294276.

- Bingbing Wen, Jihan Yao, Shangbin Feng, Chenjun Xu, Yulia Tsvetkov, Bill Howe, and Lucy Lu Wang. Know your limits: A survey of abstention in large language models. Trans. Assoc. Comput. Linguist., 13: 529–556, 2025. doi 10.1162/tacl_a_00754.

- Rongwu Xu, Zehan Qi, Zhijiang Guo, Cunxiang Wang, Hongru Wang, Yue Zhang, and Wei Xu. Knowledge conflicts for LLMs: A survey. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pages 8541–8565, 2024. doi 10.18653/v1/2024.emnlp-main.486.

- Tianyin Xu, Jiaqi Zhang, Peng Huang, Jing Zheng, Tianwei Sheng, Ding Yuan, Yuanyuan Zhou, and Shankar Pasupathy. Do not blame users for misconfigurations. In Proceedings of the Twenty-Fourth ACM Symposium on Operating Systems Principles, pages 244–259, 2013. doi 10.1145/2517349.2522727.

- Chengxiang Zhai and John Lafferty. A study of smoothing methods for language models applied to ad hoc information retrieval. In Proceedings of the 24th Annual International ACM SIGIR Conference on Research and Development in Information Retrieval, pages 334–342, 2001. doi 10.1145/383952.384019.

- Michael Zhang and Eunsol Choi. SituatedQA: Incorporating extra-linguistic contexts into QA. In Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing, pages 7371–7387, 2021. doi 10.18653/v1/2021.emnlp-main.586.

- Hao Zhong and Zhendong Su. Detecting API documentation errors. In Proceedings of the 2013 ACM SIG-PLAN International Conference on Object Oriented Programming Systems Languages and Applications, pages 803–816, 2013. doi 10.1145/2509136.2509523.
