import numpy as np, pandas as pd
rng=np.random.default_rng(21); n=2000
age=np.clip(rng.normal(36,10,n),18,70).round().astype(int)
gender=rng.choice(["Male","Female"],n,p=[.52,.48])
tier=rng.choice(["Tier 1","Tier 2","Tier 3"],n,p=[.4,.35,.25])
income=np.clip(rng.lognormal(12.9,0.45,n)*(1+0.1*(tier=="Tier 1")),150000,3000000).round(-2)
channel=rng.choice(["Online","In-Store","Mobile App"],n,p=[.4,.3,.3])
tenure=rng.integers(1,60,n)
freq=np.clip(rng.poisson(6+tenure/15+(channel=="Mobile App")*2),1,40)
aov=np.clip(900+income/900+rng.normal(0,350,n)+(channel=="Online")*250,200,None)
spend=(freq*aov).round(2)
sat=np.clip(np.round(3.4+0.00000004*income*5+rng.normal(0,.8,n)-0.02*(channel=="In-Store")*5),1,5).astype(int)
p_churn=np.clip(0.45-0.07*sat-0.003*tenure+0.0*freq,0.03,0.9)
churn=(rng.random(n)<p_churn).astype(int)
seg=pd.cut(spend,[0,np.percentile(spend,40),np.percentile(spend,80),np.inf],labels=["Bronze","Silver","Gold"]).astype(str)
df=pd.DataFrame(dict(Customer_ID=[f"CUST{i:05d}" for i in range(1,n+1)],Age=age,Gender=gender,City_Tier=tier,Annual_Income=income,
 Preferred_Channel=channel,Tenure_Months=tenure,Purchase_Frequency=freq,Avg_Order_Value=aov.round(2),Total_Spend=spend,
 Satisfaction_Score=sat,Churned=churn,Segment=seg))
df.to_csv("customer_data.csv",index=False); print(df.shape); print(df.describe().T[["mean","std"]]); print(df.Churned.mean())
