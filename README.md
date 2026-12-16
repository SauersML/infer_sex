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

The call is `Male` when

```text
y_density > 0.3566 * x_ratio + 0.2738
```

and `Female` otherwise. `DecisionThresholds` replaces the slope and intercept. The call is `Indeterminate` when nothing on X or Y was observed.

Without attempted Y loci there is no Y density, and a missing Y cannot be told from an untested one. The call is then `Female` if the X ratio is at least 0.4, and `Indeterminate` otherwise.

Variants in the PAR, and on contigs other than 1-22, X and Y, enter neither measurement. The number of attempted loci has to come from the same set of sites as the variants: with a VCF that lists only a sample's variants, every listed Y site is a called one, and the Y density says nothing.

## API Overview

*   `InferenceConfig`: The genome build (`Build37` or `Build38`), the attempted locus counts, and optional thresholds.
*   `VariantInfo`: The input struct representing a single variant's chromosome, position, and heterozygosity.
*   `SexInferenceAccumulator`: The main state machine that consumes `VariantInfo` structs.
*   `InferenceResult`: The final output, containing the `final_call` (`InferredSex`) and the `report`. The call may be `Indeterminate`, see above.
*   `EvidenceReport`: The Y density, the X heterozygosity ratio, and the counts they come from.
