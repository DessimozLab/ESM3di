# Per-query ROC AUC and average precision at each SCOPe level, from the ranked alignment order.
# Columns: qid tid qfo qsf qfa tfo tsf tfa.  Positives: that level's true positives.
# Negatives: different-fold hits, the same definition the first-FP metric uses.
# One streaming pass: AUC = (npos*nneg - sum over positives of negatives-seen-before) / (npos*nneg);
# AP  = mean over positives of precision at that positive's rank, within pos union neg.
BEGIN { FS = "\t"; OFS = "\t"; lname[1] = "family"; lname[2] = "superfamily"; lname[3] = "fold" }
function flush(  l, np) {
    if (cur == "") return
    for (l = 1; l <= 3; l++) {
        np = npos[l]
        if (np > 0 && nneg > 0)
            print cur, lname[l], (np * nneg - sumnegbefore[l]) / (np * nneg), sumprec[l] / np, np, nneg
    }
}
function reset(  l) { nneg = 0; for (l = 1; l <= 3; l++) { npos[l] = 0; sumnegbefore[l] = 0; sumprec[l] = 0; tpseen[l] = 0 } }
$1 != cur { flush(); cur = $1; reset() }
{
    same_fo = ($3 == $6); same_sf = ($4 == $7); same_fa = ($5 == $8)
    if (!same_fo) { nneg++; next }
    if (same_sf && same_fa) l = 1; else if (same_sf) l = 2; else l = 3
    npos[l]++; tpseen[l]++
    sumnegbefore[l] += nneg
    sumprec[l] += tpseen[l] / (tpseen[l] + nneg)
}
END { flush() }
