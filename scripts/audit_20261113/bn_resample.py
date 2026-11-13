"""Item 3.1 of the request of 13 Nov: Brainnetome-246 onto the grid of the network atlas, nearest neighbour,
through the headers (nibabel.processing.resample_from_to, order 0). Stops unless shape and affine match the
target. Reports the labels that survive, parcel sizes and the share of labelled voxels inside the brain mask.
    python bn_resample.py ATLAS TARGET BRAINMASK OUT.nii.gz OUT.json
"""
import json, sys
import nibabel as nib, numpy as np
from nibabel.processing import resample_from_to

src, tgt, mask, out, js = sys.argv[1:6]
a, t = nib.load(src), nib.load(tgt)
r = resample_from_to(a, (t.shape[:3], t.affine), order=0)
assert r.shape == t.shape[:3], (r.shape, t.shape)
assert np.allclose(r.affine, t.affine), (r.affine, t.affine)
lab = np.rint(np.asarray(r.dataobj)).astype(np.int16)
nib.save(nib.Nifti1Image(lab, t.affine, t.header), out)
raw = np.asarray(a.dataobj).astype(np.int16)
ids, n = np.unique(lab[lab > 0], return_counts=True)
m = np.asarray(nib.load(mask).dataobj) > 0
rep = dict(source_shape=list(a.shape), source_axcodes="".join(nib.aff2axcodes(a.affine)),
           target_axcodes="".join(nib.aff2axcodes(t.affine)), labels_in_source=int(len(np.unique(raw[raw > 0]))),
           labels_surviving=int(len(ids)), parcel_voxels_min=int(n.min()), parcel_voxels_median=float(np.median(n)),
           parcel_voxels_max=int(n.max()), labelled_voxels=int((lab > 0).sum()),
           share_labelled_inside_brain_mask=float(((lab > 0) & m).sum() / (lab > 0).sum()),
           identical_to_raw_array=bool(np.array_equal(lab, raw)),
           identical_to_raw_array_flipped_x=bool(np.array_equal(lab, raw[::-1])))
json.dump(rep, open(js, "w"), indent=1); print(rep)
