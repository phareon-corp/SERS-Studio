"""Receitas de análise em YAML: carregar, validar, salvar e comparar.

Uma receita descreve o método inteiro: molde de nome, ficha do lote, QC, ramos de
pré-processamento, descritores, discrepantes, ajustes, detecção e estatística. Ver
docs/analisador.md para o formato.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .descritores import Descritor
from .etapas import Pipeline

PASTA_RECEITAS = Path(__file__).resolve().parent.parent / "dados" / "receitas"
CHAVES = {"nome", "versao", "descricao", "molde_nome", "lote", "semente", "qc", "ramos", "descritores", "discrepantes",
          "estatistica", "ajustes", "deteccao", "excluir", "ressalvas", "calibracao", "exportar_vidro", "notas"}


class ErroReceita(ValueError):
    pass


def listar() -> list[str]:
    return sorted(p.stem for p in PASTA_RECEITAS.glob("*.yaml"))


def caminho(nome) -> Path:
    p = Path(nome)
    return p if p.suffix else PASTA_RECEITAS / f"{nome}.yaml"


def carregar(nome_ou_caminho) -> dict:
    with open(caminho(nome_ou_caminho), encoding="utf-8") as f:
        r = yaml.safe_load(f)
    validar(r)
    return r


def de_texto(texto: str) -> dict:
    r = yaml.safe_load(texto)
    validar(r)
    return r


def para_texto(r: dict) -> str:
    return yaml.safe_dump(r, allow_unicode=True, sort_keys=False, default_flow_style=None, width=110)


def salvar(r: dict, destino) -> Path:
    validar(r)
    p = caminho(destino)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(para_texto(r), encoding="utf-8")
    return p


def validar(r: dict):
    if not isinstance(r, dict):
        raise ErroReceita("a receita precisa ser um mapeamento YAML")
    desconhecidas = set(r) - CHAVES
    if desconhecidas:
        raise ErroReceita(f"chaves desconhecidas na receita: {', '.join(sorted(desconhecidas))}")
    for k in ("nome", "ramos", "descritores"):
        if k not in r:
            raise ErroReceita(f"a receita precisa de '{k}'")
    ramos = r["ramos"]
    if not isinstance(ramos, dict) or not ramos:
        raise ErroReceita("'ramos' precisa ser {nome: [etapas]}")
    for nome, etapas in ramos.items():
        try:
            Pipeline.de_lista(etapas, nome)
        except (KeyError, ValueError, TypeError) as e:
            raise ErroReceita(f"ramo '{nome}': {e}") from e
    nomes_desc = set()
    for d in r["descritores"]:
        try:
            D = Descritor.de_dict(d)
        except (TypeError, ValueError) as e:
            raise ErroReceita(f"descritor {d.get('nome')}: {e}") from e
        if D.tipo != "razao" and D.ramo not in ramos:
            raise ErroReceita(f"descritor {D.nome}: ramo '{D.ramo}' não existe")
        nomes_desc.add(D.nome)
    for d in r["descritores"]:
        if d.get("tipo") == "razao":
            for k in ("num", "den"):
                if d.get(k) not in nomes_desc:
                    raise ErroReceita(f"descritor {d['nome']}: '{d.get(k)}' não é descritor da receita")
    for a in r.get("ajustes", []) or []:
        if a.get("ramo") not in ramos:
            raise ErroReceita(f"ajuste {a.get('nome')}: ramo '{a.get('ramo')}' não existe")
    for a in r.get("deteccao", []) or []:
        if a.get("ramo") not in ramos:
            raise ErroReceita(f"detecção {a.get('nome')}: ramo '{a.get('ramo')}' não existe")
    est = r.get("estatistica")
    if est:
        for k in est.get("descritores", []):
            if k not in nomes_desc:
                raise ErroReceita(f"estatística: '{k}' não é descritor da receita")


def achatar(d, prefixo="") -> dict:
    """{'a': {'b': 1}, 'l': [{'x': 2}]} → {'a.b': 1, 'l[0].x': 2}."""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(achatar(v, f"{prefixo}.{k}" if prefixo else str(k)))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(achatar(v, f"{prefixo}[{i}]"))
    else:
        out[prefixo] = d
    return out


def diff(antes: dict, depois: dict) -> list[tuple[str, object, object]]:
    """Parâmetros que mudaram: [(caminho, antes, depois)]."""
    a, b = achatar(antes), achatar(depois)
    out = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, "∅"), b.get(k, "∅")
        if va != vb:
            out.append((k, va, vb))
    return out


def copia(r: dict) -> dict:
    return copy.deepcopy(r)
