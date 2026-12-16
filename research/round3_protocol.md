# Round 3 evaluation protocol

Declare before looking at the confirmation scores. Use the same 24 confirmation
photos and seven visits for each comparison. Report both the five original classes
and all eight. The extra three labels are cat, bus and car. Match exactly the first
named label per line. Count a strict plurality, including ties as failures.

Provisional criteria to advance to integration testing on this pilot

- Improve labelled-patch recovery by at least five percentage points over the
  unmodified baseline in both panels.
- Increase the false-positive fraction on fully unlabelled patches by at most
  one percentage point in each panel. Track wrong votes on labelled patches too.
- Keep visit-46 correct text votes within one percentage point of baseline or
  better on each of the three text splits. Check for spurious object mentions.

These are working criteria, not organizers' rules or statistical guarantees.
Each image contributes 16 correlated patches. Verify any improvement separately
before submission. The original test and audit panels have already been examined.

Compare frozen 0.25 and 0.125 edits, retraining with 24 added photos, 4× weights
on the hardest quarter of negative patches ranked by the old probe, a fixed
ReLU shrinkage of 0.15, and fitting eight classes with equal total positive
patch weight per class. For the eight-class fit use only the new training split
with complete annotation. Report an unweighted eight-class fit too.
