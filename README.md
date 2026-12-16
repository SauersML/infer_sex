# infer_sex
A high-performance, zero-dependency Rust library for classifying samples based on sex chromosome characteristics from summarized variant data.

## About

It operates on an iterator of `VariantInfo` structs in a single pass, ensuring minimal memory usage and high throughput.

The core of the library is the `SexInferenceAccumulator`, a state machine that you feed variant data into to receive a classification and a detailed evidence report.

## Highlights

*   **Performant:** Zero-dependency and processes variants in a single stream.
*   **Memory Efficient:** State machine design uses constant memory.
*   **Transparent:** The final call is accompanied by a detailed `EvidenceReport` with the counts and ratios behind it.
*   **Simple API:** A straightforward, builder-like pattern for processing data.
*   **Robust:** Supports both GRCh37/hg19 and GRCh38/hg38 genome builds.

## Usage

The primary workflow involves creating a `SexInferenceAccumulator`, processing `VariantInfo` structs from your data source (e.g., a VCF file), and finalizing the analysis to get a result.

1.  Create a configuration for your genome build.
2.  Initialize the accumulator state machine.
    ```rust
    let mut accumulator = SexInferenceAccumulator::new(config);
    ```
3.  In your application, create `VariantInfo` structs from your data.
4.  Process all variants in a single pass.
5.  Finalize the analysis to get the result. This consumes the accumulator.
6.  Use the structured result.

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

## API Overview

*   `InferenceConfig`: The genome build (`Build37` or `Build38`), and the attempted locus counts.
*   `VariantInfo`: The input struct representing a single variant's chromosome, position, and heterozygosity.
*   `SexInferenceAccumulator`: The main state machine that consumes `VariantInfo` structs.
*   `InferenceResult`: The final output, containing the `final_call` (`InferredSex`) and the `report`. The call may be `Indeterminate`, see above.
*   `EvidenceReport`: The Y density, the X heterozygosity ratio, the answers to the two questions, and the counts they come from.
