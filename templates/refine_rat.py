# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Refinement for a rat whose route-A affine is visibly imperfect: re-optimise the affine from a multi-start set of
small rotations around the current solution, with a tighter brain mask; keep the result with the best mutual information."""
import sys, json; sys.path.insert(0,"/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis/GdDTPA/scripts")
from common import *
rat=sys.argv[1]
T,M,A=load_grid()
exec(open('/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis/GdDTPA/scripts/register_t2route.py').read().split("m=arr(M); cen")[0].split("rat=sys.argv[1]")[1].replace("T,M,A=load_grid()",""))
comp=sitk.ReadTransform(CACHE+f'{rat}_t2route_template_to_dce.tfm'); aff0=comp.GetNthTransform(0); r2=comp.GetNthTransform(1)
tmask=sitk.BinaryDilate(M,[4,4,4])
def ev(tx):
    R=sitk.ImageRegistrationMethod(); R.SetMetricAsMattesMutualInformation(32); R.SetMetricFixedMask(tmask)
    R.SetMetricSamplingStrategy(R.NONE); R.SetInterpolator(sitk.sitkLinear); R.SetInitialTransform(tx,inPlace=False); return R.MetricEvaluate(T,t2v)
print('start metric',ev(aff0))
best=(ev(aff0),aff0)
for d in [(0,0,0),(0.08,0,0),(-0.08,0,0),(0,0.08,0),(0,-0.08,0),(0,0,0.08),(0,0,-0.08)]:
    for sh in [(0,0,0),(0,1.0,0),(0,-1.0,0),(0,0,1.0),(0,0,-1.0)]:
        if d!=(0,0,0) and sh!=(0,0,0): continue
        e=sitk.Euler3DTransform(); e.SetCenter(aff0.GetCenter()); e.SetRotation(*d); e.SetTranslation(sh)
        a=sitk.AffineTransform(aff0); 
        Mx=np.array(a.GetMatrix()).reshape(3,3)@np.array(e.GetMatrix()).reshape(3,3)
        a.SetMatrix(Mx.ravel().tolist()); a.SetTranslation((np.array(a.GetTranslation())+np.array(sh)).tolist())
        make(a,[2,1],[0.2,0.0],300,0.08,mask=tmask,pct=0.5).Execute(T,t2v)
        v=ev(a); sv=np.linalg.svd(np.array(a.GetMatrix()).reshape(3,3),compute_uv=False)
        print(d,sh,round(v,4),np.round(sv,3),flush=True)
        if v<best[0] and sv.min()>0.85 and sv.max()<1.18: best=(v,sitk.AffineTransform(a))
aff=best[1]; print('best',best[0])
comp=sitk.CompositeTransform(3); comp.AddTransform(aff); comp.AddTransform(r2)
sitk.WriteTransform(comp,CACHE+f'{rat}_t2route_template_to_dce.tfm')
regT2=sitk.Resample(t2v,T,aff,sitk.sitkLinear,0.0); sitk.WriteImage(regT2,CACHE+f'{rat}_t2route_T2_in_template.nii.gz')
regd=sitk.Resample(dmc,T,comp,sitk.sitkLinear,0.0); sitk.WriteImage(regd,CACHE+f'{rat}_t2route_mean_in_template.nii.gz')
overlay_fig(regT2,T,M,f'{rat}: T2-weighted scan registered to template (route A, refined)',FIG+f'registration_T2route_{rat}.png')
