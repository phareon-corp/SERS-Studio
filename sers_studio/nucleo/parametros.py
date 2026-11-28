"""Ficha de parâmetro: o que um número é, o que ele faz e de onde ele vem.

Sem Qt. Usada pelo Formulário da interface (``ui.comum.P`` herda de ``Parametro``), pelas
etapas do Analisador, pelo relatório e pelo arquivo de projeto.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from enum import Enum


class Procedencia(str, Enum):
    """De onde vem o valor de um parâmetro ou resultado."""
    MEDIDO = "medido"
    LITERATURA = "literatura"
    ESTIMADO = "estimado"
    AJUSTADO = "ajustado"
    PADRAO = "padrao_do_programa"
    ESQUEMATICO = "esquematico"

    @classmethod
    def de(cls, v) -> "Procedencia":
        if isinstance(v, cls):
            return v
        if v is None or v == "":
            return cls.PADRAO
        s = str(v).strip().lower().replace(" ", "_").replace("ã", "a")
        for p in cls:
            if s in (p.value, p.name.lower()):
                return p
        apelidos = {"padrao": cls.PADRAO, "programa": cls.PADRAO, "default": cls.PADRAO, "lit": cls.LITERATURA,
                    "estimada": cls.ESTIMADO, "ajuste": cls.AJUSTADO, "medida": cls.MEDIDO}
        if s in apelidos:
            return apelidos[s]
        raise ValueError(f"procedência desconhecida: {v!r} (use {', '.join(p.value for p in cls)})")

    @property
    def rotulo(self) -> str:
        return ROTULOS[self]

    @property
    def letra(self) -> str:
        return LETRAS[self]

    @property
    def explicacao(self) -> str:
        return EXPLICACOES[self]


ROTULOS = {Procedencia.MEDIDO: "medido", Procedencia.LITERATURA: "literatura", Procedencia.ESTIMADO: "estimado",
           Procedencia.AJUSTADO: "ajustado", Procedencia.PADRAO: "padrão do programa",
           Procedencia.ESQUEMATICO: "esquemático"}
LETRAS = {Procedencia.MEDIDO: "M", Procedencia.LITERATURA: "L", Procedencia.ESTIMADO: "E", Procedencia.AJUSTADO: "A",
          Procedencia.PADRAO: "P", Procedencia.ESQUEMATICO: "S"}
EXPLICACOES = {
    Procedencia.MEDIDO: "Vem de uma medida deste lote ou de um certificado de calibração.",
    Procedencia.LITERATURA: "Valor publicado (artigo, norma, banco de dados); ver a fonte.",
    Procedencia.ESTIMADO: "Inferido indiretamente ou assumido por falta de dado; confirmar.",
    Procedencia.AJUSTADO: "Obtido por ajuste a dados medidos; tem incerteza do ajuste.",
    Procedencia.PADRAO: "Valor padrão do programa, escolhido por ser razoável — não é medida.",
    Procedencia.ESQUEMATICO: "Só ilustrativo; não use como número físico.",
}


@dataclass
class Parametro:
    """Ficha de um parâmetro.

    Os dez primeiros campos (posicionais) são os mesmos da antiga ``P`` da interface, na
    mesma ordem; os demais são opcionais e só acrescentam explicação e procedência.
    """
    chave: str
    rotulo: str
    padrao: object
    minimo: float | None = None
    maximo: float | None = None
    passo: float | None = None
    opcoes: list | None = None
    unidade: str = ""
    log: bool = False
    dica: str = ""
    decimais: int = 3
    significado: str = ""
    efeito: str = ""
    procedencia: Procedencia | str = Procedencia.PADRAO
    fonte: str = ""
    incerteza: float | str | None = None     # absoluta (número) ou relativa ("5%")

    def __post_init__(self):
        self.procedencia = Procedencia.de(self.procedencia)

    # ------------------------------------------------------------------ texto
    def faixa_texto(self) -> str:
        if self.opcoes is not None:
            return "opções: " + ", ".join(str(o) for o in self.opcoes)
        if self.minimo is None and self.maximo is None:
            return ""
        lo = "−∞" if self.minimo is None else f"{self.minimo:g}"
        hi = "+∞" if self.maximo is None else f"{self.maximo:g}"
        return f"{lo} a {hi}" + (f" {self.unidade}" if self.unidade else "")

    def incerteza_texto(self) -> str:
        if self.incerteza in (None, ""):
            return ""
        if isinstance(self.incerteza, str):
            return f"± {self.incerteza}"
        return f"± {self.incerteza:g}" + (f" {self.unidade}" if self.unidade else "")

    def ajuda(self) -> str:
        """Texto da ficha (painel "?" e tooltip)."""
        linhas = [self.rotulo + (f" ({self.unidade})" if self.unidade else "")]
        if self.significado:
            linhas.append(f"O que é: {self.significado}")
        elif self.dica:
            linhas.append(f"O que é: {self.dica}")
        if self.efeito:
            linhas.append(f"Efeito: {self.efeito}")
        if self.significado and self.dica:
            linhas.append(f"Nota: {self.dica}")
        f = self.faixa_texto()
        if f:
            linhas.append(f"Faixa: {f}")
        linhas.append(f"Procedência: {self.procedencia.rotulo} — {self.procedencia.explicacao}")
        if self.fonte:
            linhas.append(f"Fonte: {self.fonte}")
        u = self.incerteza_texto()
        if u:
            linhas.append(f"Incerteza: {u}")
        return "\n".join(linhas)

    # ------------------------------------------------------------------ serialização
    def para_dict(self, so_valor_e_ficha=True) -> dict:
        d = asdict(self)
        d["procedencia"] = self.procedencia.value
        if so_valor_e_ficha:
            d = {k: v for k, v in d.items() if v not in (None, "", False) or k in ("padrao",)}
            d.pop("decimais", None)
        return d

    @classmethod
    def de_dict(cls, d: dict) -> "Parametro":
        nomes = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in nomes})

    def com(self, **kw) -> "Parametro":
        d = asdict(self)
        d.update(kw)
        return type(self)(**d)


def ficha(chave, rotulo, padrao, unidade="", significado="", efeito="", procedencia=Procedencia.PADRAO, fonte="",
          minimo=None, maximo=None, opcoes=None, passo=None, incerteza=None, log=False) -> Parametro:
    """Atalho legível para declarar fichas no código das etapas."""
    return Parametro(chave, rotulo, padrao, minimo, maximo, passo, opcoes, unidade, log, "", 3, significado, efeito,
                     procedencia, fonte, incerteza)
