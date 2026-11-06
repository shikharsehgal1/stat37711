"""Code for STAT 37711 Homework 2.

Run from this directory with: python run_hw2.py
Reads the data from ./data and writes metrics, plots, and predictions to ./results.
"""
from pathlib import Path
import json, math, random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.stats import norm
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, brier_score_loss, log_loss, accuracy_score
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(4)

def dump_json(obj, path):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False))

def mse(a,b): return float(mean_squared_error(np.asarray(a),np.asarray(b)))

# ---------- Problem 1: heteroskedastic Gaussian regression ----------
taxi=pd.read_parquet(DATA/'taxi_trips.parquet')
X=taxi.drop(columns='trip_duration').to_numpy(np.float32)
y=taxi.trip_duration.to_numpy(np.float32)
Xtr,Xhold,ytr,yhold=train_test_split(X,y,test_size=.2,random_state=SEED)
Xv,Xte,yv,yte=train_test_split(Xhold,yhold,test_size=.5,random_state=SEED)
sc=StandardScaler().fit(Xtr); Xtr=sc.transform(Xtr).astype('float32'); Xv=sc.transform(Xv).astype('float32'); Xte=sc.transform(Xte).astype('float32')
ym,ys=float(ytr.mean()),float(ytr.std()); ytrz=(ytr-ym)/ys; yvz=(yv-ym)/ys; ytez=(yte-ym)/ys
class GaussianMLP(nn.Module):
    def __init__(self,p):
        super().__init__(); self.body=nn.Sequential(nn.Linear(p,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,2))
    def forward(self,x):
        z=self.body(x); mu=z[:,0]; sig=torch.nn.functional.softplus(z[:,1])+1e-3
        return mu,sig
def fit_gaussian(Xa,ya,Xb,yb,epochs=35):
    model=GaussianMLP(Xa.shape[1]); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    ds=TensorDataset(torch.tensor(Xa),torch.tensor(ya)); dl=DataLoader(ds,batch_size=2048,shuffle=True)
    best=1e9; best_state=None; patience=5; wait=0
    for ep in range(epochs):
        model.train()
        for xb,ybatch in dl:
            mu,sig=model(xb); loss=(torch.log(sig)+.5*((ybatch-mu)/sig)**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            mu,sig=model(torch.tensor(Xb)); vl=(torch.log(sig)+.5*((torch.tensor(yb)-mu)/sig)**2).mean().item()
        if vl<best-1e-4: best=vl; best_state={k:v.clone() for k,v in model.state_dict().items()}; wait=0
        else: wait+=1
        if wait>=patience: break
    model.load_state_dict(best_state); return model,best,ep+1
gmodel,gval,g_epochs=fit_gaussian(Xtr,ytrz,Xv,yvz)
gmodel.eval()
with torch.no_grad():
    muz,sigz=gmodel(torch.tensor(Xte)); mu=(muz.numpy()*ys+ym); sig=sigz.numpy()*ys
p=np.clip(norm.cdf((45-mu)/sig),1e-12,1-1e-12); actual=(yte<45).astype(int)
base_p=np.full(len(yte),float((ytr<45).mean()))
taxi_results={
 'n':len(taxi),'split_n':{'train':len(ytr),'validation':len(yv),'test':len(yte)},
 'target_train_mean':ym,'target_train_sd':ys,'baseline_constant_probability':float((ytr<45).mean()),
 'model_validation_gaussian_nll_standardized':gval,'best_epoch_stopping':g_epochs,
 'test_prevalence_under_45':float(actual.mean()),
 'test_brier_mlp':float(brier_score_loss(actual,p)),'test_logloss_mlp':float(log_loss(actual,p)),
 'test_accuracy_mlp_threshold_0_5':float(accuracy_score(actual,p>=.5)),
 'test_brier_constant_prevalence':float(brier_score_loss(actual,base_p)),
 'test_logloss_constant_prevalence':float(log_loss(actual,base_p)),
 'test_accuracy_constant_threshold_0_5':float(accuracy_score(actual,base_p>=.5)),
 'test_mu_rmse_minutes':float(mean_squared_error(yte,mu)**.5),
 'test_sigma_mean_minutes':float(sig.mean())}
dump_json(taxi_results,OUT/'problem1_metrics.json')

# ---------- Problem 2: encoding retail categoricals ----------
ret=pd.read_csv(DATA/'retail.csv')
ret['StockCode']=ret.StockCode.astype(str); ret['CustomerID']=ret.CustomerID.astype('Int64').astype(str)
ret['logq']=np.log1p(ret.Quantity.astype(float))
itr,remaining=train_test_split(np.arange(len(ret)),test_size=.2,random_state=SEED)
iv,ite=train_test_split(remaining,test_size=.5,random_state=SEED)
tr=ret.iloc[itr].reset_index(drop=True); va=ret.iloc[iv].reset_index(drop=True); te=ret.iloc[ite].reset_index(drop=True)
cats=['StockCode','CustomerID']; ytr2=tr.logq.to_numpy(np.float32); yva2=va.logq.to_numpy(np.float32); yte2=te.logq.to_numpy(np.float32)
globalmean=float(ytr2.mean()); smooth=20.0
def map_target_means(ref, targets, frame):
    means={}
    for c in cats:
        agg=pd.DataFrame({'k':ref[c],'y':targets}).groupby('k').y.agg(['sum','count'])
        means[c]=((agg['sum']+smooth*globalmean)/(agg['count']+smooth)).to_dict()
    return np.column_stack([frame[c].map(means[c]).fillna(globalmean).to_numpy() for c in cats]).astype(np.float32)
# OOF target-encoded training features prevent a row's own outcome from leaking into its encoding.
oof=np.zeros((len(tr),2),np.float32)
for a,b in KFold(5,shuffle=True,random_state=SEED).split(tr): oof[b]=map_target_means(tr.iloc[a],ytr2[a],tr.iloc[b])
Zva=map_target_means(tr,ytr2,va); Zte=map_target_means(tr,ytr2,te)
te_metrics=[]; best_ridge=None
for alpha in [.01,.1,1.,10.,100.]:
    mod=Ridge(alpha=alpha).fit(oof,ytr2); pv=mod.predict(Zva); rm=float(mean_squared_error(yva2,pv)**.5)
    te_metrics.append({'alpha':alpha,'validation_RMSE_log1p':rm})
    if best_ridge is None or rm<best_ridge[0]: best_ridge=(rm,alpha,mod)
ridge_pred=best_ridge[2].predict(Zte)

vocab={}
for c in cats:
    keys=tr[c].unique().tolist(); vocab[c]={v:i+1 for i,v in enumerate(keys)} # 0=unknown
def ids(frame): return np.column_stack([frame[c].map(vocab[c]).fillna(0).to_numpy(np.int64) for c in cats])
idtr=ids(tr); idva=ids(va); idte=ids(te)
def metric(ylog,predlog):
    q=np.maximum(0,np.expm1(predlog)); truth=np.expm1(ylog)
    return {'RMSE_log1p':float(mean_squared_error(ylog,predlog)**.5),'MAE_quantity':float(mean_absolute_error(truth,q)),
            'R2_log1p':float(r2_score(ylog,predlog))}
class CatNet(nn.Module):
    def __init__(self,n1,n2,add_te=False):
        super().__init__(); self.add_te=add_te
        self.e1=nn.Embedding(n1+1,16,padding_idx=0); self.e2=nn.Embedding(n2+1,16,padding_idx=0)
        self.net=nn.Sequential(nn.Linear(32+(2 if add_te else 0),64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,ci,zt=None):
        a=torch.cat([self.e1(ci[:,0]),self.e2(ci[:,1])]+([zt] if self.add_te else []),dim=1)
        return self.net(a).squeeze(1)
def fit_catnet(add_te):
    model=CatNet(len(vocab[cats[0]]),len(vocab[cats[1]]),add_te)
    tensors=[torch.tensor(idtr),torch.tensor(oof if add_te else np.zeros((len(tr),0))),torch.tensor(ytr2)]
    ds=TensorDataset(*tensors); dl=DataLoader(ds,batch_size=4096,shuffle=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=1e-5); best=float('inf'); state=None; wait=0; patience=3
    vit=torch.tensor(idva); zv=torch.tensor(Zva); yv=torch.tensor(yva2)
    for ep in range(20):
        model.train()
        for ci,zt,yy in dl:
            pred=model(ci,zt if add_te else None); loss=((pred-yy)**2).mean(); opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad(): pv=model(vit,zv if add_te else None); vl=((pv-yv)**2).mean().item()
        if vl<best-1e-5: best=vl; state={k:v.clone() for k,v in model.state_dict().items()}; wait=0
        else: wait+=1
        if wait>=patience: break
    model.load_state_dict(state);model.eval()
    with torch.no_grad(): pred=model(torch.tensor(idte),torch.tensor(Zte) if add_te else None).numpy()
    return model,pred,best,ep+1
emb_model,emb_pred,emb_val,emb_ep=fit_catnet(False)
comb_model,comb_pred,comb_val,comb_ep=fit_catnet(True)
retail_results={'rows':len(ret),'unique_categories':{'StockCode':int(ret.StockCode.nunique()),'CustomerID':int(ret.CustomerID.nunique())},
 'splits':{'train':len(tr),'validation':len(va),'test':len(te)},'quantity_percentiles':{str(k):float(v) for k,v in ret.Quantity.quantile([.5,.9,.95,.99,.999]).items()},
 'max_quantity':int(ret.Quantity.max()),'loss_target':'log1p(Quantity), squared error',
 'target_encoding_smoothing':smooth,'target_encoding_ridge_validation_sweep':te_metrics,'selected_ridge_alpha':best_ridge[1],
 'test_metrics':{'target_encoding_ridge':metric(yte2,ridge_pred),'embeddings':metric(yte2,emb_pred),'embeddings_plus_target_encoding':metric(yte2,comb_pred)},
 'early_stopping':{'embeddings_epoch':emb_ep,'combined_epoch':comb_ep,'embeddings_val_RMSE_log1p':float(emb_val**.5),'combined_val_RMSE_log1p':float(comb_val**.5)}}
dump_json(retail_results,OUT/'problem2_metrics.json')

# ---------- Problem 3: RKS and one-hidden-layer MLP ----------
train=pd.read_csv(DATA/'train.csv'); val=pd.read_csv(DATA/'val.csv'); test=pd.read_csv(DATA/'test.csv')
Xtr3=train[['x1','x2']].to_numpy(np.float64); ytr3=train.y.to_numpy(np.float64)
Xv3=val[['x1','x2']].to_numpy(np.float64); yv3=val.y.to_numpy(np.float64); Xtest3=test[['x1','x2']].to_numpy(np.float64)
class RKS:
    def __init__(self,D=256,sigma=1.,lam=1e-3,seed=SEED):
        rng=np.random.default_rng(seed); self.W=rng.normal(0,1/sigma,size=(2,D//2));self.b=rng.uniform(0,2*np.pi,size=D//2);self.lam=lam
    def phi(self,X):
        a=X@self.W+self.b
        return np.column_stack([np.sin(a),np.cos(a)])
    def fit(self,X,y):
        p=self.phi(X); # penalize feature coefficients, leave intercept unpenalized
        A=np.column_stack([np.ones(len(X)),p]); reg=self.lam*np.eye(A.shape[1]);reg[0,0]=0
        self.coef=np.linalg.solve(A.T@A+reg,A.T@y);return self
    def predict(self,X):return np.column_stack([np.ones(len(X)),self.phi(X)])@self.coef
rks_rows=[]; best_rks=None
for D in [32,64,128,256,512,1024]:
    m=RKS(D=D,sigma=1.,lam=1e-2,seed=SEED).fit(Xtr3,ytr3)
    trm=mse(ytr3,m.predict(Xtr3)); vm=mse(yv3,m.predict(Xv3)); row={'D':D,'train_MSE':trm,'validation_MSE':vm};rks_rows.append(row)
    if best_rks is None or vm<best_rks[0]:best_rks=(vm,D)

class TinyMLP(nn.Module):
    def __init__(self,h):super().__init__();self.net=nn.Sequential(nn.Linear(2,h),nn.Tanh(),nn.Linear(h,1))
    def forward(self,x):return self.net(x).squeeze(1)
def fit_mlp(Xa,ya,Xb,yb,h,epochs=700):
    torch.manual_seed(SEED); model=TinyMLP(h); opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=1e-4)
    ds=TensorDataset(torch.tensor(Xa,dtype=torch.float32),torch.tensor(ya,dtype=torch.float32));dl=DataLoader(ds,batch_size=128,shuffle=True)
    best=float('inf');state=None;wait=0
    for ep in range(epochs):
        model.train()
        for xx,yy in dl:
            loss=((model(xx)-yy)**2).mean();opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad(): vl=((model(torch.tensor(Xb,dtype=torch.float32))-torch.tensor(yb,dtype=torch.float32))**2).mean().item()
        if vl<best-1e-6:best=vl;state={k:v.clone() for k,v in model.state_dict().items()};wait=0
        else:wait+=1
        if wait>=35:break
    model.load_state_dict(state);return model,best,ep+1
mlp_rows=[];best_mlp=None
for h in [8,16,32,64,128]:
    model,vm,ep=fit_mlp(Xtr3,ytr3,Xv3,yv3,h)
    with torch.no_grad(): tm=((model(torch.tensor(Xtr3,dtype=torch.float32)).numpy()-ytr3)**2).mean()
    row={'hidden_units':h,'epochs':ep,'train_MSE':float(tm),'validation_MSE':float(vm)};mlp_rows.append(row)
    if best_mlp is None or vm<best_mlp[0]:best_mlp=(vm,h,ep)
# final predictive models fit on train + validation with selected settings
Xall=np.vstack([Xtr3,Xv3]); yall=np.r_[ytr3,yv3]
rks_final=RKS(D=best_rks[1],sigma=1.,lam=1e-2,seed=SEED).fit(Xall,yall)
torch.manual_seed(SEED); mlp_final=TinyMLP(best_mlp[1]); opt=torch.optim.Adam(mlp_final.parameters(),lr=.01,weight_decay=1e-4)
dl=DataLoader(TensorDataset(torch.tensor(Xall,dtype=torch.float32),torch.tensor(yall,dtype=torch.float32)),batch_size=128,shuffle=True)
for _ in range(best_mlp[2]):
    mlp_final.train()
    for xx,yy in dl:
        loss=((mlp_final(xx)-yy)**2).mean();opt.zero_grad();loss.backward();opt.step()
mlp_final_epochs=best_mlp[2]
pr=rks_final.predict(Xtest3)
with torch.no_grad(): pm=mlp_final(torch.tensor(Xtest3,dtype=torch.float32)).numpy()
pd.DataFrame({'prediction':pr}).to_csv(OUT/'rks_test_predictions.csv',index=False,header=False)
pd.DataFrame({'prediction':pm}).to_csv(OUT/'mlp_test_predictions.csv',index=False,header=False)
# plots: data and both fitted response surfaces
plt.figure(figsize=(7,5)); sca=plt.scatter(Xtr3[:,0],Xtr3[:,1],c=ytr3,s=14,cmap='viridis');plt.colorbar(sca,label='y');plt.xlabel('x1');plt.ylabel('x2');plt.title('Problem 3: training data');plt.tight_layout();plt.savefig(OUT/'problem3_training_data.png',dpi=180);plt.close()
def surface(fn,title,name):
    xx=np.linspace(-3,3,180); yy=np.linspace(-3,3,180); a,b=np.meshgrid(xx,yy); grid=np.c_[a.ravel(),b.ravel()]; z=fn(grid).reshape(a.shape)
    plt.figure(figsize=(7,5));plt.contourf(a,b,z,levels=30,cmap='viridis');plt.colorbar(label='predicted y');plt.xlabel('x1');plt.ylabel('x2');plt.title(title);plt.tight_layout();plt.savefig(OUT/name,dpi=180);plt.close()
surface(rks_final.predict,'Problem 3: selected RKS surface','problem3_rks_surface.png')
surface(lambda a:mlp_final(torch.tensor(a,dtype=torch.float32)).detach().numpy(),'Problem 3: selected MLP surface','problem3_mlp_surface.png')
p3_results={'n':{'train':len(train),'validation':len(val),'test_unlabeled':len(test)},'rks_sweep':rks_rows,'best_rks_D':best_rks[1],
 'mlp_sweep':mlp_rows,'best_mlp_hidden_units':best_mlp[1],
 'selected_validation_MSE':{'RKS':float(best_rks[0]),'MLP':float(best_mlp[0])},
 'test_prediction_rows':{'RKS':len(pr),'MLP':len(pm)},'refit_MLP_epochs':mlp_final_epochs,
 'rks_parameters':{'sigma':1.0,'ridge_lambda':.01},'mlp_parameters':{'activation':'tanh','learning_rate':.01,'weight_decay':1e-4,'batch_size':128}}
dump_json(p3_results,OUT/'problem3_metrics.json')
for key,xkey,xlabel,stem,title in [('rks_sweep','D','Number of random features D','problem3_rks_sweep','RKS'),('mlp_sweep','hidden_units','Hidden units','problem3_mlp_sweep','MLP')]:
    for loss_name,loss_label in [('train_MSE','training'),('validation_MSE','validation')]:
        plt.figure(figsize=(6,4)); plt.plot([r[xkey] for r in p3_results[key]],[r[loss_name] for r in p3_results[key]],marker='o')
        plt.xlabel(xlabel); plt.ylabel('MSE'); plt.title(f'{title} hyperparameter sweep - {loss_label}'); plt.grid(alpha=.25); plt.tight_layout()
        plt.savefig(OUT/f'{stem}_{loss_name}.png',dpi=180); plt.close()

print(json.dumps({'problem1':taxi_results,'problem2':retail_results,'problem3':p3_results},indent=2))
