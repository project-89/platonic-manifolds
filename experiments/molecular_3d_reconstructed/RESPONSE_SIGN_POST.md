## Story Emerging from the Data

I checked whether accounting for the squeeze already present in each molecule helps predict bending, and whether the apparent reversals survive a more detailed calculation. The answer was mixed. Restoring each molecule’s own tension improved predictions, but simpler methods did slightly better, and some reversals disappeared. The next test should check whether this improvement survives a more accurate treatment of the electrons.

## Technical Details & Receipts

**PRELIMINARY / EXPLORATORY · M3D-11 supplement.** At `7f6a1b4`, both receipt manifests verified. Recomputed from saved forces and weights, all restored predictions and group RMSEs agreed within `7e-17`. Equal-group live RMSE fell from 0.065873 to 0.051823, versus mean 0.060058, direct 0.051148 and fixed 0.051367. Live detection rose from 0/5 to 4/5, with one false alarm. Of 10 compressed cases, CO2-92 and N2O-92 flipped positive with 6-31+G(d,p). HCN-92, HNC-92 and HNC-96 stayed negative. None were unresolved. Both calculations share RHF and code. Prescribed bends cannot establish free-molecule instability.
