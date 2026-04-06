from __future__ import annotations

import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

COLUNAS = ["idade", "diagnostico", "astigmatismo", "taxa lacrimal", "tipo de lente"]
DATA = [
    ["infantil", "miopia", "não", "reduzida", "nenhuma"],
    ["infantil", "miopia", "sim", "normal", "gelatinosa"],
    ["infantil", "hipermetropia", "não", "normal", "gelatinosa"],
    ["infantil", "hipermetropia", "sim", "normal", "dura"],
    ["adolescente", "miopia", "não", "reduzida", "gelatinosa"],
    ["adolescente", "miopia", "sim", "reduzida", "nenhuma"],
    ["adolescente", "miopia", "não", "normal", "dura"],
    ["adolescente", "hipermetropia", "não", "reduzida", "gelatinosa"],
    ["adolescente", "hipermetropia", "sim", "normal", "dura"],
    ["adulto", "miopia", "não", "normal", "gelatinosa"],
    ["adulto", "miopia", "sim", "normal", "dura"],
    ["adulto", "miopia", "sim", "normal", "gelatinosa"],
    ["adulto", "hipermetropia", "não", "reduzida", "nenhuma"],
    ["adulto", "hipermetropia", "sim", "normal", "gelatinosa"],
    ["adulto", "hipermetropia", "não", "normal", "gelatinosa"],
]

FEATURE_COLS = ["idade", "diagnostico", "astigmatismo", "taxa lacrimal"]
TARGET_COL = "tipo de lente"


def build_dataframe() -> pd.DataFrame:
    return pd.DataFrame(DATA, columns=COLUNAS)


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    X = pd.get_dummies(
        df[FEATURE_COLS],
        columns=FEATURE_COLS,
        prefix_sep="__",
        dtype=int,
    )
    return X, list(X.columns)


def split_feature_name(dummy_col: str) -> tuple[str, str]:
    attr, val = dummy_col.split("__", 1)
    return attr, val


def extract_rules_if_then(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
) -> list[str]:
    tree = clf.tree_
    rules: list[str] = []

    def class_at_leaf(node_id: int) -> str:
        counts = tree.value[node_id][0]
        idx = int(counts.argmax())
        return class_names[idx]

    def recurse(node_id: int, parts: list[str]) -> None:
        if tree.children_left[node_id] == -1:
            consequente = class_at_leaf(node_id)
            antecedente = " E ".join(parts) if parts else "(sem condições — raiz)"
            rules.append(f"SE {antecedente}, ENTÃO {TARGET_COL} = {consequente}")
            return

        feat_idx = tree.feature[node_id]
        thresh = tree.threshold[node_id]
        fname = feature_names[feat_idx]
        attr, val = split_feature_name(fname)

        left_id = tree.children_left[node_id]
        right_id = tree.children_right[node_id]

        left_parts = parts + [f"{attr} != {val}"]
        recurse(left_id, left_parts)

        right_parts = parts + [f"{attr} = {val}"]
        recurse(right_id, right_parts)

        _ = thresh

    recurse(0, [])
    return rules


def train_rule_model(df: pd.DataFrame) -> tuple[DecisionTreeClassifier, pd.DataFrame, list[str]]:
    y = df[TARGET_COL]
    X_enc, _ = encode_features(df)
    clf = DecisionTreeClassifier(
        criterion="gini",
        random_state=42,
    )
    clf.fit(X_enc, y)
    return clf, X_enc, list(clf.classes_)


def predict_lente(
    clf: DecisionTreeClassifier,
    train_columns: pd.Index,
    paciente: dict[str, str],
) -> str:
    row = pd.DataFrame([paciente])
    X_new = pd.get_dummies(
        row,
        columns=FEATURE_COLS,
        prefix_sep="__",
        dtype=int,
    )
    X_new = X_new.reindex(columns=train_columns, fill_value=0)
    return str(clf.predict(X_new)[0])


def main() -> None:
    df = build_dataframe()
    print("=== DataFrame (amostra) ===")
    print(df.to_string(index=False))
    print()

    clf, X_enc, _ = train_rule_model(df)
    feature_names = list(X_enc.columns)

    print("=== Métrica no treino da árvore ===")
    print(
        "Critério: impureza de Gini — em cada nó, escolhe-se o split que reduz a "
        "impureza ponderada dos filhos (homogeneidade das classes nos ramos)."
    )
    acc = clf.score(X_enc, df[TARGET_COL])
    print(f"Acurácia no conjunto de treino: {acc:.4f}")
    print()

    print("=== Regras (formato SE ... ENTÃO ...) ===")
    rules = extract_rules_if_then(clf, feature_names, list(clf.classes_))
    for i, r in enumerate(rules, 1):
        print(f"{i}. {r}")
    print()

    print("=== Árvore (export_text — referência compacta) ===")
    print(export_text(clf, feature_names=feature_names))
    print()

    paciente_ficticio = {
        "idade": "adulto",
        "diagnostico": "miopia",
        "astigmatismo": "sim",
        "taxa lacrimal": "normal",
    }
    pred = predict_lente(clf, X_enc.columns, paciente_ficticio)
    print("=== Teste prático (paciente fictício) ===")
    print(f"Atributos: {paciente_ficticio}")
    print(f"Predição ({TARGET_COL}): {pred}")


if __name__ == "__main__":
    main()
