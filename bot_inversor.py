#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Bot Inversor BYMA - Estrategia Compuesta Semanal
Ejecución automática vía PythonAnywhere
"""

import subprocess
import sys

# Instalar dependencias (solo la primera vez)
def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package, "--quiet"])

install('python-telegram-bot==20.7')
install('pandas')
install('yfinance')
install('numpy')
install('requests')

import yfinance as yf
from telegram import Bot
import pandas as pd
import numpy as np
import datetime
import asyncio
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# CONFIGURACIÓN - MODIFICÁ ESTOS VALORES
# ==========================================
   import os
   TELEGRAM_TOKEN = os.environ.get('TELEGRAM_TOKEN', 'TOKEN_POR_DEFECTO')
   CHAT_ID = os.environ.get('CHAT_ID', 'CHAT_ID_POR_DEFECTO')

ACCIONES = [
    "GGAL.BA", "YPFD.BA", "PAMP.BA", "ALUA.BA", "TXAR.BA",
    "CEPU.BA", "SUPV.BA", "BMA.BA", "TGSU2.BA", "BYMA.BA",
    "CRES.BA", "BBAR.BA", "EDN.BA", "METR.BA", "TGNO4.BA"
]

TIER_1 = ["CRES.BA", "PAMP.BA", "METR.BA"]
TIER_2 = ["YPFD.BA", "ALUA.BA", "CEPU.BA"]
NO_OPERAR = ["GGAL.BA", "SUPV.BA", "BMA.BA", "BYMA.BA", "BBAR.BA", "EDN.BA", "TXAR.BA"]

# ==========================================
# FUNCIONES
# ==========================================
def descargar_y_aplanar(ticker, periodos="90d"):
    try:
        data = yf.download(ticker, period=periodos, interval="1d", progress=False, auto_adjust=True)
        if data.empty or len(data) < 30:
            return None
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')
        data = data.dropna(subset=['Close', 'Volume'])
        return data
    except Exception as e:
        return None

def calcular_score_institucional(data):
    if data is None or len(data) < 30:
        return None
    score = 50
    vol_ult_10 = float(data['Volume'].tail(10).mean())
    vol_ult_30 = float(data['Volume'].tail(30).mean())
    if vol_ult_30 > 0:
        ratio_vol = vol_ult_10 / vol_ult_30
        if ratio_vol > 1.5:
            score += 15
        elif ratio_vol > 1.2:
            score += 8
    data['Cuerpo_Pct'] = abs(data['Close'] - data['Open']) / (data['High'] - data['Low']).replace(0, np.nan)
    data['Volumen_Rel'] = data['Volume'] / data['Volume'].rolling(20).mean().replace(0, np.nan)
    velas_inst = len(data[(data['Cuerpo_Pct'] > 0.7) & (data['Volumen_Rel'] > 1.5)])
    if velas_inst > 5:
        score += 15
    elif velas_inst > 3:
        score += 8
    data['Gap'] = data['Open'] - data['Close'].shift(1)
    data['Precio_Anterior'] = data['Close'].shift(1)
    gaps_sig = len(data[(abs(data['Gap']) > data['Precio_Anterior'] * 0.02) & (data['Volume'] > data['Volume'].rolling(20).mean() * 1.3)])
    if gaps_sig > 3:
        score += 15
    elif gaps_sig > 1:
        score += 8
    data['Retorno'] = data['Close'].pct_change()
    volatilidad = float(data['Retorno'].tail(20).std()) if len(data) >= 20 else 0.03
    if volatilidad < 0.02 and vol_ult_10 > vol_ult_30:
        score += 10
    return min(100, max(0, score))

def calcular_rsi(data, window=14):
    delta = data['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calcular_volume_profile_simple(data):
    if data is None or len(data) < 20:
        return None
    precio_actual = float(data['Close'].iloc[-1])
    precio_min = float(data['Low'].min())
    precio_max = float(data['High'].max())
    if precio_min == precio_max:
        return {'poc': precio_actual, 'va_high': precio_actual, 'va_low': precio_actual}
    data['Precio_Tipico'] = (data['High'] + data['Low'] + data['Close']) / 3
    num_bins = 10
    bins = np.linspace(precio_min, precio_max, num_bins + 1)
    profile = []
    for i in range(num_bins):
        nivel_inf = bins[i]
        nivel_sup = bins[i + 1]
        nivel_medio = (nivel_inf + nivel_sup) / 2
        volumen_bin = 0
        for _, row in data.iterrows():
            if nivel_inf <= float(row['Precio_Tipico']) <= nivel_sup:
                volumen_bin += float(row['Volume'])
        profile.append({'nivel': nivel_medio, 'volumen': volumen_bin})
    df_profile = pd.DataFrame(profile)
    poc_idx = int(df_profile['volumen'].idxmax())
    poc = float(df_profile.loc[poc_idx, 'nivel'])
    va_high = poc * 1.15
    va_low = poc * 0.85
    return {'poc': poc, 'va_high': va_high, 'va_low': va_low, 'precio_actual': precio_actual}

def calcular_score_screener(data):
    if data is None or len(data) < 20:
        return None
    score = 50
    close = float(data['Close'].iloc[-1])
    prev = float(data['Close'].iloc[-2])
    cambio = ((close - prev) / prev) * 100
    data['RSI'] = calcular_rsi(data)
    rsi = float(data['RSI'].iloc[-1])
    if rsi < 30:
        score += 20
    elif rsi < 40:
        score += 10
    elif rsi > 70:
        score -= 10
    if cambio < -5:
        score += 10
    elif cambio > 5:
        score -= 5
    vol_hoy = float(data['Volume'].iloc[-1])
    vol_prom = float(data['Volume'].tail(21).head(20).mean())
    if vol_prom > 0:
        ratio_vol = vol_hoy / vol_prom
        if ratio_vol > 2:
            score += 10
        elif ratio_vol > 1.5:
            score += 5
    return min(100, max(0, score))

async def estrategia_compuesta_semanal():
    bot = Bot(token=TELEGRAM_TOKEN)
    print("🔍 Iniciando Estrategia Compuesta Semanal...")
    fecha = datetime.datetime.now().strftime('%d/%m/%Y')
    resultados = []
    
    for ticker in ACCIONES:
        print(f"   Analizando {ticker}...")
        data = descargar_y_aplanar(ticker, "90d")
        if data is None:
            continue
        score_inst = calcular_score_institucional(data)
        vp = calcular_volume_profile_simple(data)
        score_screener = calcular_score_screener(data)
        if score_inst is None:
            continue
        data['RSI'] = calcular_rsi(data)
        rsi_actual = float(data['RSI'].iloc[-1])
        precio_actual = float(data['Close'].iloc[-1])
        
        if ticker in TIER_1:
            tier = "Tier 1"
            tier_emoji = "🟢"
        elif ticker in TIER_2:
            tier = "Tier 2"
            tier_emoji = "🟡"
        elif ticker in NO_OPERAR:
            tier = "No Operar"
            tier_emoji = "🔴"
        else:
            tier = "Sin datos"
            tier_emoji = "⚪"
        
        distancia_poc = None
        if vp:
            distancia_poc = ((precio_actual - vp['poc']) / vp['poc']) * 100
        
        if score_inst >= 70 and ticker in (TIER_1 + TIER_2):
            if rsi_actual < 40 and distancia_poc and abs(distancia_poc) < 10:
                senal = "A+"
                senal_emoji = "🟢🟢🟢"
            else:
                senal = "A"
                senal_emoji = "🟢🟢"
        elif score_inst >= 70 and ticker not in (TIER_1 + TIER_2 + NO_OPERAR):
            senal = "B"
            senal_emoji = "🟡"
        elif 50 <= score_inst < 60:
            senal = "NO COMPRAR"
            senal_emoji = "🔴"
        else:
            senal = "Neutral"
            senal_emoji = "⚪"
        
        resultados.append({
            'ticker': ticker,
            'nombre': ticker.replace('.BA', ''),
            'score_inst': score_inst,
            'rsi': rsi_actual,
            'score_screener': score_screener,
            'tier': tier,
            'tier_emoji': tier_emoji,
            'senal': senal,
            'senal_emoji': senal_emoji,
            'precio': precio_actual,
            'distancia_poc': distancia_poc
        })
    
    resultados.sort(key=lambda x: x['score_inst'], reverse=True)
    
    # MENSAJE 1
    msg1 = f"🎯 *ESTRATEGIA COMPUESTA SEMANAL*\n📅 {fecha}\n📊 Análisis de {len(resultados)} acciones\n\n━━━━━━━━━━━━━━━━━━━━\n\n"
    senales_a_mas = len([r for r in resultados if r['senal'] in ['A+', 'A']])
    senales_no_comprar = len([r for r in resultados if r['senal'] == 'NO COMPRAR'])
    msg1 += f"*📈 RESUMEN EJECUTIVO*\n\n✅ Señales de compra (A+ o A): {senales_a_mas}\n🔴 Zona de no tocar: {senales_no_comprar}\n⚪ Neutrales: {len(resultados) - senales_a_mas - senales_no_comprar}\n\n━━━━━━━━━━━━━━━━━━━━\n\n*🏆 TOP 5 OPORTUNIDADES*\n\n"
    
    top_oportunidades = [r for r in resultados if r['senal'] in ['A+', 'A']][:5]
    if top_oportunidades:
        for i, r in enumerate(top_oportunidades, 1):
            msg1 += f"{i}. {r['senal_emoji']} *{r['nombre']}* - Señal {r['senal']}\n   {r['tier_emoji']} {r['tier']} | Score Inst: {r['score_inst']}\n   💲 ${r['precio']:,.2f} | RSI: {r['rsi']:.1f}\n"
            if r['distancia_poc'] is not None:
                msg1 += f"   🎯 vs POC: {r['distancia_poc']:+.1f}%\n"
            msg1 += f"   📊 Screener: {r['score_screener']}\n\n"
    else:
        msg1 += "⚠️ No hay señales A+ o A esta semana.\n\n"
    msg1 += "━━━━━━━━━━━━━━━━━━━━\n_Señal A+ = Score ≥70 + Tier 1/2 + RSI<40 + cerca del POC_\n_Señal A = Score ≥70 + Tier 1/2_"

    # MENSAJE 2
    msg2 = f"🚫 *ZONA DE NO TOCAR (Score 50-59)*\n📅 {fecha}\n\n_Backtesting: 61% de probabilidad de perder dinero_\n\n"
    no_comprar = [r for r in resultados if r['senal'] == 'NO COMPRAR']
    if no_comprar:
        for r in no_comprar:
            msg2 += f"🔴 *{r['nombre']}* - Score: {r['score_inst']}\n   💲 ${r['precio']:,.2f} | RSI: {r['rsi']:.1f}\n\n"
    else:
        msg2 += "✅ No hay acciones en zona de no tocar esta semana.\n\n"
    msg2 += "━━━━━━━━━━━━━━━━━━━━\n_NO operar estas acciones hasta que el score suba a 60+_"

    # MENSAJE 3
    msg3 = f"📊 *ANÁLISIS COMPLETO POR ACCIÓN*\n📅 {fecha}\n\n"
    for r in resultados:
        msg3 += f"*{r['nombre']}* {r['senal_emoji']}\n   Señal: {r['senal']} | {r['tier_emoji']} {r['tier']}\n   Score Inst: {r['score_inst']} | RSI: {r['rsi']:.1f}\n   Screener: {r['score_screener']}\n"
        if r['distancia_poc'] is not None:
            msg3 += f"   vs POC: {r['distancia_poc']:+.1f}%\n"
        msg3 += "\n"
    msg3 += "━━━━━━━━━━━━━━━━━━━━\n*📌 REGLAS DE ORO:*\n✅ Comprar solo Señal A+ o A\n✅ Mantener mínimo 20 días\n❌ NO comprar Señal 'NO COMPRAR'\n❌ NO vender antes de 10 días"

    await bot.send_message(chat_id=CHAT_ID, text=msg1, parse_mode="Markdown")
    await bot.send_message(chat_id=CHAT_ID, text=msg2, parse_mode="Markdown")
    await bot.send_message(chat_id=CHAT_ID, text=msg3, parse_mode="Markdown")
    print("✅ Estrategia Compuesta Semanal enviada a Telegram")

def main():
    asyncio.run(estrategia_compuesta_semanal())

if __name__ == "__main__":
    main()
