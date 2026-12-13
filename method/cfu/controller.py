"""Retain-metric dual projection and Schur-complement module selection in adapter coordinates."""
import numpy as np
import torch
from scipy.optimize import minimize
from runtime import CFG


def project(adapter,jac,limits,history,distill,fisher):
    # A block has a single positive damping scale plus a per-coordinate empirical Fisher.
    # Normalize the metric by a single scalar, which leaves relative geometry unchanged.
    scale=max(fisher.mean().item(),1.e-12)
    pre=(fisher/scale+CFG["fisher_ridge"]).reciprocal()
    offsets=[0]
    for ix in range(len(CFG["layers"])):
        start=ix*2*len(CFG["projections"])
        offsets.append(offsets[-1]+sum(p.numel() for p in list(adapter.factors)[start:start+2*len(CFG["projections"])]))
    J=torch.stack(jac);h=np.array(history,bool);a=~h
    HJ=J*pre
    gram_by=[(HJ[:,l:r]@J[:,l:r].T).double().cpu().numpy() for l,r in zip(offsets,offsets[1:])]
    # Standardize by the full diagonal so a single unusually large gradient cannot dominate layer selection.
    norm=np.sqrt(np.maximum(np.diag(sum(gram_by)),1.e-12))
    def quality(c):
        mat=c/norm[:,None]/norm[None,:]
        active=mat[np.ix_(a,a)]
        if h.any() and a.any():
            ah=mat[np.ix_(a,h)]
            active=active-ah@np.linalg.pinv(mat[np.ix_(h,h)],rcond=1.e-6)@ah.T
        return float(np.diag(active).min()) if a.any() else float(np.trace(mat))
    selected=[]
    for _ in range(len(gram_by)):
        opts=[i for i in range(len(gram_by)) if i not in selected]
        selected.append(max(opts,key=lambda i:quality(sum([gram_by[t] for t in selected]+[gram_by[i]]))))
        if len(selected)>=2 and quality(sum(gram_by[i] for i in selected))>=.65*quality(sum(gram_by)):break
    for i,(l,r) in enumerate(zip(offsets,offsets[1:])):
        if i not in selected:pre[l:r]=0
    HJ=J*pre
    c=sum(gram_by[i] for i in selected)
    # KL supplies the unconstrained update; the dual adjusts it to the route/history inequalities.
    d0=-pre*distill
    unit=(J@d0).abs().max().item()
    d0*=min(CFG["target_step"]/max(unit,1.e-8),CFG["step_rms"]/max(float(d0.square().mean().sqrt()),1.e-12))
    b=np.array(limits)
    predicted0=(J@d0).cpu().double().numpy()
    diag=np.maximum(np.sqrt(np.maximum(np.diag(c),0)),1.e-6)
    z=c/diag[:,None]/diag[None,:];z=(z+z.T)*.5
    rhs=(predicted0-b)/diag
    # Elastic dual upper bound prevents unbounded weights if sampled local constraints conflict.
    sol=minimize(lambda u:(float(.5*u@z@u-u@rhs),z@u-rhs),np.zeros(len(b)),jac=True,
                 method="L-BFGS-B",bounds=[(0,100.)]*len(b),options={"maxiter":150,"ftol":1.e-12,"gtol":1.e-8})
    dual=torch.as_tensor(sol.x/diag,device=J.device,dtype=J.dtype)
    direction=d0-dual@HJ
    rms=float(direction.square().mean().sqrt())
    direction*=min(1.,CFG["step_rms"]/max(rms,1.e-12))
    predicted=(J@direction).cpu().tolist()
    if not torch.isfinite(direction).all():raise ValueError("nonfinite projected update")
    return direction,dict(layers=[CFG["layers"][i] for i in selected],conditional=quality(c),
                          dual_converged=bool(sol.success),predicted=predicted,bounds=limits,
                          active_rows=int(a.sum()),historical_rows=int(h.sum()),preclip_rms=rms)
