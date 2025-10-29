import os
from dotenv import load_dotenv
import openai
import re
import pandas as pd
from unidecode import unidecode 
import numpy as np

load_dotenv()
openai.api_key=os.getenv("API_GPT")

def generate_comment(category):
    prompt = f"Genera un comentario breve(no mas de 5 palabras), sobre un problema de la categoría: {category}."
    try:
        response = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Eres un asistente que genera comentarios breves y coherentes."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=10,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return f"Sin comentario automático sobre {category}"
    

def clean_comment_text(text:str)->str:
    if pd.isnull(text):
        return ""
    s=unidecode(str(text)).lower().strip()
    s = re.sub(r'http\S+|www\.\S+', '', s)              # quitar urls
    s = re.sub(r'[^a-z0-9\s]', ' ', s)                  # solo letras, números y espacios
    s = re.sub(r'\s+', ' ', s).strip()                  # colapsar espacios
    return s

def normalize_comments(df,comment_col='comentario',keep_original=True):
    if comment_col not in df.columns:
        return df
    if keep_original:
        df[f'{comment_col}_orig']=df[comment_col]
    df[comment_col]=df[comment_col].apply(clean_comment_text)
    return df

def _cosine_sim(a,b):
    a=np.array(a,dtype=float)
    b=np.array(b,dtype=float)
    if np.linalg.norm(a)==0 or np.linalg.norm(b)==0:
        return 0.0
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))

def replace_incoherent_comments(df,category_col='categoria_del_problema',comment_col='comentario',threshold=0.72,embeddings_model='text-embedding-3-small',rewrite_model='gpt-4o-mini',max_rows=None):
    rows=df.index if max_rows is None else df.index[:max_rows]
    changed=[]
    for i in rows:
        cat=str(df.at[i,category_col]) if pd.notnull(df.at[i,category_col]) else ''
        com = str(df.at[i, comment_col]) if pd.notnull(df.at[i, comment_col]) else ''
        if not com or not cat:
            continue
        try:
            emb_resp=openai.embeddings.create(model=embeddings_model,input=[com,f'Categoria: {cat}'])
            emb_com=emb_resp.data[0].embedding
            emb_cat=emb_resp.data[1].embedding
            sim=_cosine_sim(emb_com,emb_cat)
        except Exception:
            continue
        if sim<threshold:
            try:
                prompt=(f'Categoria: {cat}.\nComentario orignal: {com}\n'
                        'Genera un comentario breve (max 12 palabras) coherente con la categoria')
                resp=openai.chat.completions.create(
                    model=rewrite_model,
                    messages=[
                        {'role':'system','content':'Eres un asistente que reescribe comentarios para que sean coherentes con la categoría'},
                        {'role':'user','content':prompt}
                    ],
                    max_tokens=40,
                    temperature=0.6
                )
                new_comment=resp.choices[0].message.content.strip()
                if new_comment:
                    df.at[i,comment_col]=clean_comment_text(new_comment)
                    changed.append(i)
            except Exception:
                continue
        return changed

