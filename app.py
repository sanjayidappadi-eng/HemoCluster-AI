import io
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score, accuracy_score, precision_recall_fscore_support, confusion_matrix)
from sklearn.model_selection import train_test_split
from scipy.optimize import linear_sum_assignment

st.set_page_config(page_title='HemoCluster AI', page_icon='🩸', layout='wide')
st.markdown('''<style>.stApp {background:linear-gradient(135deg,#101827,#182b3c);color:#eef4ff} [data-testid="stMetric"] {background:#23374b;border:1px solid #476078;border-radius:15px;padding:18px} h1,h2,h3 {color:#f2f6ff}</style>''', unsafe_allow_html=True)
st.title('🩸 HemoCluster AI')
st.caption('Blood parameter analysis • Unsupervised patient grouping • Research prototype')
st.warning('Educational research only. Clusters and anomaly flags are not medical diagnoses. Use de-identified data and consistent laboratory units.')
PARAMS={'Hb':('g/dL',13.5),'RBC':('10^6/µL',4.8),'WBC':('10^3/µL',7.0),'PLT':('10^3/µL',250.),'HCT':('%',42.),'MCV':('fL',88.),'MCH':('pg',29.),'MCHC':('g/dL',33.),'RDW':('%',13.)}
ALIASES={'Hb':['hb','hgb','hemoglobin','haemoglobin'],'RBC':['rbc','red blood cell count'],'WBC':['wbc','white blood cell count'],'PLT':['plt','platelets','platelet count'],'HCT':['hct','hematocrit','haematocrit'],'MCV':['mcv'],'MCH':['mch'],'MCHC':['mchc'],'RDW':['rdw','rdw-cv']}
def demo():
    rng=np.random.default_rng(42)
    centers=[[13.8,4.8,7,250,42,88,29,33,13],[9.2,3.6,7,270,30,73,23,31,17],[13.5,4.7,16,320,41,88,29,33,14]]
    frames=[]
    for i,c in enumerate(centers):
        a=rng.normal(c,[.8,.3,1.2,30,3,4,2,1,1],(100,9))
        f=pd.DataFrame(a,columns=PARAMS);f['Label']=f'Synthetic group {i+1}';frames.append(f)
    return pd.concat(frames,ignore_index=True).round(2)

def normalize(df):
    rename={}
    for c in df.columns:
        for p,aliases in ALIASES.items():
            if str(c).strip().lower() in aliases: rename[c]=p
    return df.rename(columns=rename)

@st.cache_resource
def reader():
    import easyocr
    return easyocr.Reader(['en'],gpu=False)

def extract(text):
    result={}
    for p,aliases in ALIASES.items():
        for alias in sorted(aliases,key=len,reverse=True):
            m=re.search(r'(?<![\w])'+re.escape(alias)+r'\s*[:=]?\s*(\d+(?:\.\d+)?)',text,re.I)
            if m: result[p]=float(m.group(1));break
    return result

mode=st.sidebar.radio('Input source',['Synthetic demo','CSV / Excel','Manual entry','Image / PDF report','Live API'])
algorithm=st.sidebar.selectbox('Clustering algorithm',['K-Means','DBSCAN'])
k=st.sidebar.slider('K-Means clusters',2,8,3)
eps=st.sidebar.slider('DBSCAN epsilon',0.2,5.0,1.2)
min_samples=st.sidebar.slider('DBSCAN minimum samples',2,20,5)
contamination=st.sidebar.slider('Expected anomaly fraction',0.01,0.20,0.05)
reference=None; incoming=None; df=None
try:
    if mode=='Synthetic demo': df=demo();st.info('Synthetic data: metrics do not establish clinical performance.')
    elif mode=='CSV / Excel':
        f=st.file_uploader('Upload de-identified CBC dataset',type=['csv','xlsx'])
        if f: df=pd.read_csv(f) if f.name.lower().endswith('.csv') else pd.read_excel(f)
    elif mode=='Manual entry':
        cols=st.columns(3); values={}
        for i,(p,(unit,default)) in enumerate(PARAMS.items()): values[p]=cols[i%3].number_input(f'{p} ({unit})',min_value=0.,value=default)
        incoming=pd.DataFrame([values])
    elif mode=='Image / PDF report':
        f=st.file_uploader('Upload CBC report (not microscope image)',type=['png','jpg','jpeg','pdf'])
        if f:
            if st.button('Extract report text'):
                with st.spinner('Extracting text...'):
                    if f.name.lower().endswith('.pdf'):
                        import fitz
                        doc=fitz.open(stream=f.getvalue(),filetype='pdf'); parts=[]
                        for page in doc:
                            t=page.get_text()
                            if not t.strip(): t='\n'.join(reader().readtext(page.get_pixmap(dpi=160).tobytes('png'),detail=0))
                            parts.append(t)
                        text='\n'.join(parts)
                    else: text='\n'.join(reader().readtext(f.getvalue(),detail=0))
                    st.session_state['ocr_text']=text
            if 'ocr_text' in st.session_state:
                text=st.text_area('Verify extracted text',st.session_state['ocr_text']); values=extract(text)
                st.warning('Correct OCR values and convert units before analysis. Missing fields remain blank.')
                incoming=st.data_editor(pd.DataFrame([values],columns=list(PARAMS)),key='ocr_edit')
    else:
        st.info('Live input via HTTPS JSON endpoint. Refresh manually or enable polling. Endpoint must return a record or list of records with CBC fields.')
        url=st.text_input('HTTPS endpoint'); token=st.text_input('Optional bearer token',type='password')
        poll=st.checkbox('Poll every 10 seconds')
        if poll:
            from streamlit_autorefresh import st_autorefresh
            st_autorefresh(interval=10000,key='live_poll')
        if url and (st.button('Fetch latest readings') or poll):
            import requests
            if not url.startswith('https://'): raise ValueError('Use HTTPS.')
            r=requests.get(url,headers={'Authorization':f'Bearer {token}'} if token else {},timeout=10);r.raise_for_status(); data=r.json()
