# infer_sex (Python)

Infers genetic sex from variant calls. This is a port of the Rust crate [`infer_sex`](https://github.com/SauersML/infer_sex) with the same coordinates, constants and rule, so the same variants give the same call. The [rule](https://github.com/SauersML/infer_sex#algorithm) and what it was tested on are described there.

```bash
pip install infer_sex
```

It needs only numpy.

```python
from infer_sex import SexInferer, platform_from_bim

inferer = SexInferer("hg38", platform_from_bim("cohort.bim", build="hg38"))
result = inferer.infer_from_plink("cohort", sample="NA12878")

result.final_call                   # InferredSex.MALE, .FEMALE or .INDETERMINATE
result.is_female                    # also .is_male and .is_indeterminate
result.report.y_genome_density      # None if it cannot be computed
result.report.x_autosome_het_ratio
result.report.x_copies              # 1, 2 or None
result.report.has_y                 # True, False or None
result.report.as_dict()             # these and the counts behind them
```

## Platform

The rule needs to know how many sites were tried, called or not: those on chromosomes 1 to 22, and those on Y outside the pseudoautosomal regions. `platform_from_bim(path, build=...)` and `platform_from_vcf(path, build=...)` count them in a file; with known counts, use `PlatformDefinition(n_attempted_autosomes=..., n_attempted_y_nonpar=...)`. The samples have to come from the same set of sites.

## Inputs

* `infer_from_plink(prefix, sample=0)` reads a variant-major `.bed/.bim/.fam`. `sample` is an IID, a FID or a row number from 0. Only the sample's genotypes are read, so a very large `.bed` is no problem.
* `infer_from_vcf(path, sample=None)` reads a `.vcf` or `.vcf.gz`. `sample` is a name or a column number from 0; without it the first sample is used, with a warning if there are more.
* `infer_from_arrays(chrom, pos, is_het)` takes parallel arrays. `chrom` holds names, or the codes 0 for an autosome, 1 for X and 2 for Y.
* `infer_from_records(records)` takes `(chrom, pos, is_het)` triples; for many variants the arrays are much faster.

Leave out missing genotypes; the two file readers do so themselves. Names may be `X` or `chrX`, or PLINK's numbers: 23 and 25 are X, 24 is Y and 26 is mitochondrial. Records on other contigs are ignored, except that `infer_from_records` rejects a contig it does not know.

For data that arrives in pieces, fill an accumulator:

```python
acc = inferer.accumulator()
acc.add("X", 100_000_000, True)     # one variant
acc.add_batch(chrom, pos, is_het)   # arrays
acc.snapshot()                      # the counts so far
result = acc.finish()               # the call; more variants may follow
```

## Errors

`InvalidPlatformCounts` means that the platform has no autosomal sites, and `ObservedExceedsAttempted` that more variants came in than the platform has sites. Both are an `InferenceError`.
