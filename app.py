from flask import Flask, render_template, request, redirect, url_for, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

#Colocar os modelos gerados pelo arquivo de execute do repositorio TccModels dentro da pasta de modelos
modelos = {
    "Naive Bayes": joblib.load("modelos/NaiveBayes_treinado.pkl"),
    "Árvore de Decisão": joblib.load("modelos/DecisionTree_treinado.pkl"),
    "Random Forest": joblib.load("modelos/RandomForest_treinado.pkl"),
    "SVM": joblib.load("modelos/SVM_treinado.pkl"),
    "MLP": joblib.load("modelos/MLP_treinado.pkl")
}

mapeamento = {
    "home_ownership": {
        "Hipotecada": "MORTGAGE",
        "Alugada": "RENT",
        "Própria": "OWN",
        "Qualquer": "ANY",
        "Outro": "OTHER",
        "Nenhuma": "NONE"
    },
    "purpose": {
        "Consolidação de dívidas": "debt_consolidation",
        "Cartão de crédito": "credit_card",
        "Melhoria da casa": "home_improvement",
        "Médico": "medical",
        "Pequenos negócios": "small_business",
        "Carro": "car",
        "Férias": "vacation"
    },
    "verification_status": {
        "Verificado por Fonte": "Source Verified",
        "Não Verificado": "Not Verified",
        "Verificado": "Verified"
    },
    "addr_state": {
        "Califórnia": "CA",
        "Texas": "TX",
        "Nova Iorque": "NY",
        "Florida": "FL",
        "Nova Jersey": "NJ"
    },
    "emp_length": {
        "Menos de 1 ano": "< 1 year",
        "2 anos": "2 years",
        "3 anos": "3 years",
        "4 anos": "4 years",
        "5 anos": "5 years",
        "6 anos": "6 years",
        "7 anos": "7 years",
        "8 anos": "8 years",
        "9 anos": "9 years",
        "Mais de 10 anos": "10+ years"
    }
}

colunas_ordenadas = [
    "home_ownership", "loan_amnt",  "purpose", "addr_state",
    "verification_status", "annual_inc", "dti", "open_acc",
    "revol_bal", "revol_util", "emp_length", "fico_range_avg"
]

CSV_FILE = "clientes.csv"

if not os.path.exists(CSV_FILE):
    pd.DataFrame(columns=[
        "id", "nome", "loan_amnt", "annual_inc", "dti", "open_acc",
        "revol_bal", "revol_util", "fico_range_avg", "home_ownership",
        "purpose", "verification_status", "addr_state", "emp_length"
    ]).to_csv(CSV_FILE, index=False)

def get_next_id():
    if not os.path.exists(CSV_FILE) or os.path.getsize(CSV_FILE) == 0:
        return 1
    
    df = pd.read_csv(CSV_FILE)
    if df.empty or 'id' not in df.columns:
        return 1
    return df['id'].max() + 1

def prever_com_modelo(modelo, dados):

    if hasattr(modelo, 'predict_proba'):
        probabilidades = modelo.predict_proba(dados)[:, 1]
        probabilidade = probabilidades[0] * 100
    else:
        scores = modelo.decision_function(dados)
        probabilidade = (scores[0] - scores.min()) / (scores.max() - scores.min()) * 100
    
    resultado = "REPROVADO" if probabilidade > 30 else "APROVADO"
    cor = "danger" if probabilidade > 30 else "success"
    icone = "❌" if probabilidade > 30 else "✅"
    
    return {
        "resultado": resultado,
        "probabilidade": f"{probabilidade:.1f}%",
        "cor": cor,
        "icone": icone
    }

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/clientes")
def listar_clientes():
    df = pd.read_csv(CSV_FILE)
    clientes = df.to_dict("records")
    return render_template("lista_clientes.html", clientes=clientes)

@app.route("/consulta", methods=["GET", "POST"])
def consulta():
    if request.method == "POST":
        dados = request.form.to_dict()

        df = pd.read_csv(CSV_FILE)
        dados["id"] = get_next_id() 

        for campo in mapeamento:
            dados[campo] = mapeamento[campo][dados[campo]]

        revol_bal = float(dados["revol_bal"])
        revol_util_reais = float(dados["revol_util_reais"])
        dados["revol_util"] = (revol_util_reais / revol_bal) * 100 if revol_bal > 0 else 0

        df = pd.concat([df, pd.DataFrame([dados])], ignore_index=True)
        df.to_csv(CSV_FILE, index=False)

        return redirect(url_for("resultados", id=dados["id"]))
    
    return render_template("nova_consulta.html", opcoes=mapeamento)

@app.route("/resultados/<int:id>")
def resultados(id):
    try:
        df = pd.read_csv(CSV_FILE)
        cliente = df[df["id"] == id].iloc[0]
        
        dados_modelo = pd.DataFrame([cliente[colunas_ordenadas]])
        
        resultados_modelos = {}
        for nome_modelo, modelo in modelos.items():
            resultados_modelos[nome_modelo] = prever_com_modelo(modelo, dados_modelo)
        
        return render_template("resultados.html",
                             resultados_modelos=resultados_modelos,
                             cliente=cliente.to_dict(),
                             id=id,
                             opcoes=mapeamento)
    
    except Exception as e:
        return render_template('erro.html', erro=str(e))

@app.route("/remover_cliente/<int:id>", methods=["POST"])
def remover_cliente(id):
    df = pd.read_csv(CSV_FILE)
    df = df[df["id"] != id] 
    df.to_csv(CSV_FILE, index=False)
    return redirect(url_for("listar_clientes"))

if __name__ == "__main__":
    app.run(debug=True)