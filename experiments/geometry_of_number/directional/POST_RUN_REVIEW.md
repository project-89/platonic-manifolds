# Independent checks on the two readings

Separate readers checked the original verdict and the later use of response size. Each reconstructed its decisions using a different path through the saved evidence. The extra calibration still limits what the second result can tell us.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY.** Both reviews below are verbatim. The wait labels 0 and 32 are numerators in units of 1/16 of a time unit. The second review covers a post hoc diagnostic outside the preregistration.

### Locked study

> We tested whether separate cues could recover both turns after the moving parts were reset. They could, even when the triangles shared a site. The ordered bonds retained the directions, and adding the separate readings predicted every clean choice. When opposite turns used the same cue, the reader returned the older turn. The later turn weakened after a longer wait even in isolation, so the next test should vary the background bond strength independently of elapsed time.
>
> ## Technical Details & Receipts
>
> **R-U6 post-run audit · PASS for the specified reader and histories · PRELIMINARY / EXPLORATORY.** Source `41712782512c57d955e517e171bd3fb51e5db885` directly precedes receipts `b7889717c132baf418c67741d5d3a79f35364935`. Verified all 49 locked files, the bundle digest and 11 receipt hashes. Manifest SHA-256 `ef5ca2766cf78dafe37415e29ee3053788cb152def6d62e438c1839bea2b5103`.
>
> I inspected the projected quaternion and adaptive bond laws and independently recomputed checkpoint capital, pulse and reset checks, readings from final bonds, controls, clean predictions and all error-sweep counts. I did not import the scorer or rerun the full simulation. Maximum capital discrepancy was `1.71e-13`. No autonomous checkpoint loss or refinement decision changes occurred.
>
> At both waits, `8/8` disjoint and `24/24` shared histories and their solitary controls passed at `e=.001`. Minimum strict paired error limits were `0.002154256` and `0.001163049`, respectively by wait. Opposed repeats gave `0/2` joint successes at each wait. Frozen, doubled, quiet, mean and symmetrized controls tied. Global and selective reversals behaved as predicted. These deterministic cases on one supplied XOR table establish neither general capacity nor a need for nonlinear combination.

### Post hoc amplitude check

> Could a single reading reveal the order of turns written at the same place? The check passed for every tested history at both spacings. The earlier turn left a stronger trace, so matching directions reinforced each other and opposing directions left a smaller signal pointing the way the earlier turn went. The next test should fix the reader in advance and try fresh locations and timings.
>
> ## Technical Details & Receipts
>
> **PRELIMINARY / EXPLORATORY · Post hoc.** No leakage into the centers or prediction found. From `b7889717c132baf418c67741d5d3a79f35364935` I verified the design and live arrays against their SHA-256 manifest. I independently built all centers from saved `early_v`, `late_v` and `quiet_v` traces using the disjoint-group references to solitary jobs 36, 37, 48 and 49. I classified repeat jobs 32–35 by sorted adjacent midpoints before comparing labels. Both query copies were identical. Center discrepancies were below `5e-16` and strict radius discrepancies below `4.4e-16`. The diagnostic reproduced its JSON byte for byte.
>
> | Wait | Exact and robust at 0.001 | Strict radius for ++ and −− | Strict radius for +− and −+ |
> |---|---|---|---|
> | 0 | 4/4 | 0.00430469742514 | 0.00164473845631 |
> | 32 | 4/4 | 0.00232686655877 | 0.00233720549534 |
>
> The guarantee covers normalized scalar observation error strictly below each radius with fixed centers. Equality permits a tie. This reader knows the site, spacing and four allowed histories and uses separately measured solitary controls. The original sign-only reader still fails opposing repeats. These deterministic cases establish neither blind recovery nor generalization.
>
> - `experiments/geometry_of_number/directional/collision.py` SHA-256 `500a6adc7136d3170b7c590cb85fe87df3d385d5a522878cdee24109fb013513`
> - `results/geometry_of_number/directional/collision.json` SHA-256 `81bf058e8dedb513ce20761464a9ac507c36d8975848271f09ea4cf8463e979f`
