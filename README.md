# infer_sex

A Rust library without dependencies that infers genetic sex from variant calls, in one pass and in constant memory. A [Python port](https://github.com/SauersML/infer_sex/tree/main/python) makes the same calls.

## Usage

```rust
use infer_sex::{
    Chromosome, GenomeBuild, InferenceConfig, InferredSex, PlatformDefinition,
    SexInferenceAccumulator, VariantInfo,
};

let config = InferenceConfig {
    build: GenomeBuild::Build38,
    platform: PlatformDefinition {
        n_attempted_autosomes: 2_000,
        n_attempted_y_nonpar: 1_000,
    },
};

// Every fourth call is heterozygous, on the autosomes and on X, and none of the Y was read.
let mut acc = SexInferenceAccumulator::new(config);
for i in 0..2_000 {
    let is_heterozygous = i % 4 == 0;
    let pos = 10_000_000 + 50_000 * i;
    acc.process_variant(&VariantInfo { chrom: Chromosome::Autosome, pos, is_heterozygous });
    acc.process_variant(&VariantInfo { chrom: Chromosome::X, pos, is_heterozygous });
}

let result = acc.finish().expect("valid platform counts");
assert_eq!(result.final_call, InferredSex::Female);
```

Pass only variants that were called. The two attempted counts say how many were tried, called or not: the sites on chromosomes 1 to 22, and the Y sites for which `GenomeBuild::is_in_y_non_par` holds. Count them in a BIM or similar file, over the same set of sites that the variants come from.

The result has the `final_call`, `Male`, `Female` or `Indeterminate`, and a `report` with the measurements below, the answers to the two questions and the counts behind them.

## Algorithm

Two measurements decide the call. Both are relative to the sample's own autosomes, so call rate and platform density cancel out.

1.  **Y density:** the share of attempted Y loci outside the pseudoautosomal regions (PAR) that were called, divided by the same share for the autosomes. Near 0 without a Y chromosome.
2.  **X heterozygosity ratio:** the heterozygosity of X outside the PAR, divided by that of the autosomes. Near 0 with a single X chromosome.

Each answers one question: how many X chromosomes, and is there a Y? The rate has to be on one side of a gap, and the other answer has to be improbable: less than 1 in 1,000 for the number of loci read.

| Rate | Below | Above |
|---|---|---|
| X heterozygosity ratio | 0.2: one X | 0.35: two X |
| Y density | 0.3: no Y | 0.6: a Y |

The two answers together make the call:

| | A Y | No Y | No answer |
|---|---|---|---|
| One X | `Male` | `Indeterminate` | `Male` |
| Two X | `Indeterminate` | `Female` | `Female` |
| No answer | `Male` | `Indeterminate` | `Indeterminate` |

A question has no answer when, for example, only a handful of loci were read. One X without a Y, or two X with one, can also be a mixture of two people. A missing Y alone is no call, because some men have lost the Y in the sampled tissue.

Neighbouring X variants are inherited together, so a window of 250 kb counts as one heterozygous call at most.

The gaps come from the Omni 2.5 and Affymetrix 6.0 arrays of the 1000 Genomes Project: 99.7% of men have an X ratio below 0.09 and 99% of women one above 0.5; all women have a Y density of at most 0.28 and 99% of men one above 0.67. On those same arrays, with all their loci, this many people get the wrong call or none:

| | People | Wrong, with Y loci | No call, with Y loci | Wrong, without | No call, without |
|---|---|---|---|---|---|
| Omni 2.5 | 2,275 | 1 | 14 | 11 | 2 |
| Affymetrix 6.0 | 3,450 | 1 | 15 | 7 | 7 |

The gaps have not been tested on any other array.

Variants in the PAR, and on contigs other than 1-22, X and Y, enter neither measurement. The number of attempted loci has to come from the same set of sites as the variants: with a VCF that lists only a sample's variants, every listed Y site is a called one. So a Y on which no call is missing is left out, and X decides. X alone cannot tell a man with two X chromosomes from a woman: he is called `Female`.
