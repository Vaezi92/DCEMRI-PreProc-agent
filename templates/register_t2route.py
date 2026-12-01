# ORIGINAL SCRIPT FROM AN EARLIER STUDY - read for ideas, do not run. Paths are that study's; its frame interval and
# voxel sizes were removed (set to None): take them from study/study.yaml and the NIfTI header of the current data.
"""Route A registration: rat T2-weighted scan -> template directly (rigid -> affine, Mattes mutual information),
then DCE time-mean -> own T2 (rigid, same session). Initial rotation: 90 deg about left-right (scan headers carry
the rat's anterior axis along scanner z), and both 0 and 180 deg roll about the anterior-posterior axis are tried
(rat-03 and rat-04 were scanned in the opposite position)."""
import sys, json; sys.path.insert(0,"/gpfs/fs3/archive/dkell12_lab/mohammad/CompartmentModeling-agent/POD_analysis/GdDTPA/scripts")
from common import *
rat=sys.argv[1]
T,M,A=load_grid()
def n4(img):
    shr=sitk.Shrink(img,[2,2,2]); hm=sitk.OtsuThreshold(shr,0,1,200)
    f=sitk.N4BiasFieldCorrectionImageFilter(); f.SetMaximumNumberOfIterations([30,20]); f.Execute(shr,hm)
    return sitk.Cast(img/sitk.Cast(sitk.Exp(f.GetLogBiasFieldAsImage(img)),sitk.sitkFloat32),sitk.sitkFloat32)
t2v=n4(sitk.ReadImage(CACHE+f'{rat}_T2_native.nii.gz',sitk.sitkFloat32))
dmc=n4(sitk.ReadImage(CACHE+f'{rat}_dce_mean_native.nii.gz',sitk.sitkFloat32))
fmask=sitk.BinaryDilate(M,[6,6,6])
def make(tx,shrink,smooth,iters,lr,mask=None,pct=0.3):
    R=sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(32); R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(pct,seed=1)
    if mask is not None: R.SetMetricFixedMask(mask)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(lr,1e-4,iters,relaxationFactor=0.6)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel(shrink); R.SetSmoothingSigmasPerLevel(smooth); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(tx,inPlace=True); return R
m=arr(M); cen=M.TransformContinuousIndexToPhysicalPoint(np.argwhere(m>0).mean(0).tolist())
R90=np.array([[1,0,0],[0,0,1],[0,-1,0]],float)
best=None
for roll in [0.0,np.pi]:
    Rz=np.array([[np.cos(roll),-np.sin(roll),0],[np.sin(roll),np.cos(roll),0],[0,0,1]])
    init=sitk.Euler3DTransform(); init.SetCenter(cen); init.SetMatrix((Rz@R90).ravel().tolist())
    R=sitk.ImageRegistrationMethod(); R.SetMetricAsMattesMutualInformation(24)
    R.SetMetricSamplingStrategy(R.NONE); R.SetInterpolator(sitk.sitkLinear); R.SetMetricFixedMask(fmask)
    R.SetOptimizerAsExhaustive([0,0,0,6,6,6],stepLength=1.0); R.SetOptimizerScales([1]*6)
    R.SetShrinkFactorsPerLevel([4]); R.SetSmoothingSigmasPerLevel([0.5]); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    vals=[]; R.AddCommand(sitk.sitkIterationEvent,lambda: vals.append((R.GetMetricValue(),tuple(R.GetOptimizerPosition()))))
    R.SetInitialTransform(sitk.Euler3DTransform(init),inPlace=True); R.Execute(T,t2v)
    vals.sort(key=lambda v:v[0])
    for c in [v[1] for v in vals[:3]]:
        for dp in [-0.15,0,0.15]:
            tx=sitk.Euler3DTransform(init); tx.SetParameters(c); p=list(tx.GetParameters()); p[0]+=dp; tx.SetParameters(p)
            R2=make(tx,[4,2],[0.5,0.25],200,1.0,mask=fmask); R2.Execute(T,t2v); v=R2.GetMetricValue()
            if best is None or v<best[0]: best=(v,sitk.Euler3DTransform(tx),roll)
print(rat,'best roll',round(best[2],2),'metric',round(best[0],4),flush=True)
rig=best[1]
make(rig,[4,2,1],[0.4,0.2,0.0],300,0.5,mask=fmask).Execute(T,t2v)
aff=sitk.AffineTransform(3); aff.SetMatrix(rig.GetMatrix()); aff.SetTranslation(rig.GetTranslation()); aff.SetCenter(rig.GetCenter())
make(aff,[2,1],[0.2,0.0],300,0.3,mask=fmask).Execute(T,t2v)
sv=np.linalg.svd(np.array(aff.GetMatrix()).reshape(3,3),compute_uv=False)
fallback=False
if sv.min()<0.85 or sv.max()>1.18:
    fallback=True; aff=sitk.AffineTransform(3); aff.SetMatrix(rig.GetMatrix()); aff.SetTranslation(rig.GetTranslation()); aff.SetCenter(rig.GetCenter())
print(rat,'affine scales',np.round(sv,3),'fallback rigid' if fallback else '',flush=True)
r2=sitk.Euler3DTransform(); r2.SetCenter(dmc.TransformContinuousIndexToPhysicalPoint([63.5]*3))
make(r2,[2,1],[0.3,0.0],200,0.3,pct=0.2).Execute(t2v,dmc)
comp=sitk.CompositeTransform(3); comp.AddTransform(aff); comp.AddTransform(r2)
sitk.WriteTransform(comp,CACHE+f'{rat}_t2route_template_to_dce.tfm')
json.dump(dict(roll=best[2],affine_scales=sv.tolist(),fallback_rigid=fallback,dce_to_t2_rigid=list(r2.GetParameters())),open(CACHE+f'{rat}_t2route_params.json','w'))
regT2=sitk.Resample(t2v,T,aff,sitk.sitkLinear,0.0); sitk.WriteImage(regT2,CACHE+f'{rat}_t2route_T2_in_template.nii.gz')
regd=sitk.Resample(dmc,T,comp,sitk.sitkLinear,0.0); sitk.WriteImage(regd,CACHE+f'{rat}_t2route_mean_in_template.nii.gz')
overlay_fig(regT2,T,M,f'{rat}: T2-weighted scan registered to template (route A)',FIG+f'registration_T2route_{rat}.png')
print(rat,'done',flush=True)
