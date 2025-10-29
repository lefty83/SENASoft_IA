import pandas as pd
from unidecode import unidecode
from utils import generate_comment,normalize_comments,replace_incoherent_comments

def load_dataset(path):
    df=pd.read_csv(path)
    return df

def normalice_columns(df):
    df.columns=[unidecode(col.strip().replace(' ','_').lower()) for col in df.columns]
    return df

def mapping_values_text(df):
    df['genero']=df['genero'].str.lower().map({'f':'f','m':'m','otro':'otro'})
    df['categoria_del_problema']=[unidecode(str(row).strip().replace(' ','_').lower()) for row in df['categoria_del_problema']]
    df['nivel_de_urgencia']=[unidecode(str(row).strip().replace(' ','_').lower()) for row in df['nivel_de_urgencia']]
    df['ciudad']=[unidecode(str(row).strip().replace(' ','_').lower()) for row in df['ciudad']]
    return df

def mapping_values_number(df):
    df['genero']=df['genero'].str.lower().map({'f':0,'m':1,'otro':2}).astype(int)
    df['categoria_del_problema']=df['categoria_del_problema'].str.lower().map({'salud':0,'medio_ambiente':1,'seguridad':2,'educacion':3})
    df['nivel_de_urgencia']=df['nivel_de_urgencia'].str.lower().map({'urgente':0,'no_urgente':1})
    df['ciudad']=df['ciudad'].str.lower().map({'manizales':0,'santa_marta':1,'medellin':2,'bogota':3,'cartagena':4,'cali':5,'barranquilla':6,'pereira':7,'cucuta':8,'bucaramanga':9})
    df['fecha_del_reporte']=pd.to_datetime(df['fecha_del_reporte'], format='%Y-%m-%d', errors='raise')
    return df

def show_values_nulls(df):
    faltantes=df.isnull().any(axis=1).sum()
    total=len(df)
    porcentaje=(faltantes/total)*100
    print(f"Filas con valores nulos: {faltantes} de {total} ({porcentaje:.2f}%)")
    print(df.isnull().sum())

def delete_values_nulls(df):
    df_clean = df.dropna()
    print(f"Filas eliminadas: {len(df) - len(df_clean)}")
    print(f"Filas restantes: {len(df_clean)}")
    return df_clean

def clean_data(df):
    if 'edad' in df.columns:
        df['edad']=df['edad'].fillna(df['edad'].median()).astype(int)

    if 'genero' in df.columns:
        df['genero'] = df['genero'].fillna('Otro')
    
    return df

def anonimyze(df):
    if 'nombre' in df.columns:
        df=df.drop(columns=['nombre'])
    return df

def fill_comments(df):
    if 'comentario' in df.columns and 'categoria_del_problema' in df.columns:
        def generate(row):
            if pd.isnull(row['comentario']) or row ['comentario'].strip()=='':
                return generate_comment(row['categoria_del_problema'])
            else:
                return row['comentario']
        df['comentario']=df.apply(generate,axis=1)
    return df

if __name__=="__main__":
    path="./data/dataset_comunidades_senasoft.csv"
    df=load_dataset(path)
    df=normalice_columns(df)
    df=anonimyze(df)
    df=clean_data(df)
    df=delete_values_nulls(df)
    df=mapping_values_text(df)
    df=normalize_comments(df,comment_col='comentario',keep_original=True)
    changed=replace_incoherent_comments(df,max_rows=2000,threshold=0.72)
    print(f'Reescritos {len(changed)}, {changed}')
    df=mapping_values_number(df)
    #df=fill_comments(df)
    #df=show_values_nulls(df)
    print(df.head())
    df.to_csv("./data/dataset_normalizado.csv",index=False)
