import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import requests
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score, accuracy_score, precision_recall_fscore_support, confusion_matrix
from scipy.optimize import linear_sum_assignment
st.set_page_config(page_title='HemoCluster AI', page_icon='🩸', layout='wide')
st.title('🩸 HemoCluster AI')
st.warning('Research only. Use de-identified CBC data in consistent units; not a diagnosis.')
params = ['Hb','RBC','WBC','PLT','HCT','MCV','MCH','MCHC','RDW']
units = ['g/dL','10^6/µL','10^3/µL','10^3/µL','%','fL','pg','g/dL','%']
defaults = [13.5,4.8,7.,250.,42.,88.,29.,33.,13.]
mode = st.sidebar.radio('Input',['Demo','CSV / Excel','Manual','Image / PDF','Live API'])
algo = st.sidebar.selectbox('Algorithm',['K-Means','DBSCAN'])
k = st.sidebar.slider('Clusters',2,8,3)
rng = np.random.default_rng(42)
centers = [defaults,[9.2,3.6,7,270,30,73,23,31,17],[13.5,4.7,16,320,41,88,29,33,14]]
df = pd.concat([pd.DataFrame(rng.normal(c,[.8,.3,1.2,30,3,4,2,1,1],(100,9)),columns=params).assign(Label=i) for i,c in enumerate(centers)],ignore_index=True)
incoming = None
@st.cache_resource
def ocr():
    import easyocr
    return easyocr.Reader(['en'],gpu=False)
try:
    if mode == 'CSV / Excel':
        f = st.file_uploader('Upload CBC dataset',type=['csv','xlsx'])
        if f is None: st.stop()
        df = pd.read_csv(f) if f.name.lower().endswith('.csv') else pd.read_excel(f)
    elif mode == 'Manual':
        incoming = pd.DataFrame([{p:st.number_input(f'{p} ({u})',min_value=0.,value=v) for p,u,v in zip(params,units,defaults)}])
    elif mode == 'Image / PDF':
        f = st.file_uploader('Upload CBC report',type=['png','jpg','jpeg','pdf'])
        if f is None: st.stop()
        if f.name.lower().endswith('.pdf'):
            import fitz
            with fitz.open(stream=f.getvalue(),filetype='pdf') as doc:
                text = '\n'.join(p.get_text() or '\n'.join(ocr().readtext(p.get_pixmap(dpi=160).tobytes('png'),detail=0)) for p in doc)
        else: text = '\n'.join(ocr().readtext(f.getvalue(),detail=0))
        text = st.text_area('Verify OCR text and units',text)
        values = {p:float(m.group(1)) for p in params if (m:=re.search(r'\b'+p+r'\s*[:=]?\s*(\d+(?:\.\d+)?)',text,re.I))}
        incoming = st.data_editor(pd.DataFrame([values],columns=params,dtype=float))
    elif mode == 'Live API':
        url = st.text_input('HTTPS JSON endpoint')
        if not url.startswith('https://') or not st.button('Fetch readings'): st.stop()
        response = requests.get(url,timeout=10); response.raise_for_status()
        data = response.json(); incoming = pd.DataFrame(data if isinstance(data,list) else [data])
except Exception as e:
    st.error(str(e)); st.stop()
df = df.rename(columns={c:p for c in df.columns for p in params if str(c).strip().lower()==p.lower()})
features = [p for p in params if p in df and pd.to_numeric(df[p],errors='coerce').replace([np.inf,-np.inf],np.nan).notna().any()]
if len(features)<2 or len(df)<=k: st.error('Need at least two CBC columns and more records than clusters.'); st.stop()
X = df[features].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
X = X.fillna(X.median()); scaler = StandardScaler(); Z = scaler.fit_transform(X)
model = KMeans(n_clusters=k,n_init=10,random_state=42) if algo=='K-Means' else DBSCAN(eps=1.2,min_samples=5)
labels = model.fit_predict(Z); detector = IsolationForest(contamination=.05,random_state=42).fit(Z)
df['Cluster'] = labels; df['Detected'] = np.where(detector.predict(Z)==-1,'Anomaly','Typical')
if mode!='CSV / Excel': st.info('Synthetic reference data; scores are not clinical performance.')
a,b,c = st.columns(3)
a.metric('Records',len(df)); b.metric('Clusters',len(set(labels)-{-1})); c.metric('Detected',int((df['Detected']=='Anomaly').sum()))
P = PCA(n_components=2).fit_transform(Z)
st.plotly_chart(px.scatter(x=P[:,0],y=P[:,1],color=labels.astype(str),title='Patient Clusters'))
mask = labels!=-1
if 1<len(set(labels[mask]))<mask.sum(): st.metric('Silhouette Score',round(silhouette_score(Z[mask],labels[mask]),3))
if 'Label' in df and df['Label'].notna().all():
    actual = df['Label'].astype(str); table = pd.crosstab(actual[mask],labels[mask])
    r,c = linear_sum_assignment(-table.to_numpy()); mapping = {table.columns[j]:str(table.index[i]) for i,j in zip(r,c)}
    pred = [mapping.get(x,'Unmapped') for x in labels]
    p,r,f,_ = precision_recall_fscore_support(actual,pred,average='weighted',zero_division=0)
    st.caption('In-sample cluster agreement, not independent test accuracy.')
    for col,(name,val) in zip(st.columns(4),[('Accuracy',accuracy_score(actual,pred)),('Precision',p),('Recall',r),('F1 Score',f)]): col.metric(name,f'{val:.2%}')
    names = sorted(set(actual)|set(pred))
    st.plotly_chart(px.imshow(confusion_matrix(actual,pred,labels=names),x=names,y=names,text_auto=True,title='Confusion Matrix (actual rows, predicted columns)'))
else: st.info('Add a ground-truth Label column for classification metrics.')
if incoming is not None:
    st.subheader('New patient analysis — synthetic reference')
    new = incoming.reindex(columns=features).apply(pd.to_numeric,errors='coerce')
    if new.empty or not np.isfinite(new.to_numpy()).all(): st.warning('Provide all required CBC values in consistent units.')
    else:
        scaled = scaler.transform(new); incoming['Detected'] = np.where(detector.predict(scaled)==-1,'Anomaly','Typical')
        if algo=='K-Means': incoming['Cluster'] = model.predict(scaled)
        else: st.info('DBSCAN does not predict new patient clusters.')
        st.dataframe(incoming); st.download_button('Download patient results',incoming.to_csv(index=False),'patient.csv')
st.dataframe(df)
st.download_button('Download Results',df.to_csv(index=False),'results.csv')
