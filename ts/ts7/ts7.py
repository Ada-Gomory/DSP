 # %% [markdown]
"""
Usando el archivo ecg.mat que contiene un registro electrocardiográfico (ECG) registrado durante una prueba de esfuerzo, junto con una serie de variables descriptas a continuación. Diseñe y aplique los filtros digitales necesarios para mitigar las siguientes fuentes de contaminación:

- Ruido causado por el movimiento de los electrodos (Alta frecuencia).
- Ruido muscular (Alta frecuencia).
- Movimiento de la línea de base del ECG, inducido en parte por la respiración (Baja frecuencia).

**Ayuda:** Los detalles de cómo acceder a ecg.mat los pueden encontrar en lectura_sigs.py

Archivo *ECG.mat*

(variables)

- **ecg_lead**: Registro de ECG muestreado a $f_s = 1$ KHz durante una prueba de esfuerzo
- **qrs_pattern1**: Complejo de ondas QRS normal
- **heartbeat_pattern1**: Latido normal
- **heartbeat_pattern2**: Latido de origen ventricular
- **qrs_detections**: vector con las localizaciones (en # de muestras) donde ocurren los latidos

**Se pide:**

**a)** Establezca una plantilla de diseño para los filtros digitales que necesitará para que la señal de ECG se asemeje a los latidos promedio en cuanto a suavidad de los trazos y nivel isoeléctrico nulo.
**Ayuda:** Utilice los resultados del ancho de banda estimado del ECG **en la Tarea Semanal** anterior. Tome como referencia las siguientes morfologías promedio para evaluar cualitativamente la efectividad de los filtros diseñados.

By Created by Agateller (Anthony Atkielski), converted to svg by atom. - SinusRhythmLabels.png, Public Domain, Link

```python
atenuacion = 40 # dB

ws1 = ?? # Hz
wp1 = ?? # Hz
wp2 = ?? # Hz
ws2 = ?? # Hz

# plantilla normalizada a Nyquist en dB
frecs = np.array([0.0,         ws1,         wp1,   wp2,   ws2,         nyq_frec   ]) / nyq_frec
gains = np.array([-atenuacion, -atenuacion, -ripple, -ripple, -atenuacion, -atenuacion])

# convertimos a veces para las funciones de diseño
gains = 10**(gains/20)
```

**b)** ¿Cómo obtuvo dichos valores? Describa el procedimiento para establecer los valores de la plantilla.

**c)** Diseñe **al menos** dos filtros FIR y dos IIR para su comparación. Verifique que la respuesta en frecuencia responda a la plantilla de diseño.

**Ayuda:** Para los filtros IIR adopte las aproximaciones de módulo de máxima planicidad, Chebyshev y Cauer. Para los FIR, utilice las metodologías de ventanas, cuadrados mínimos y Parks-Mc Clellan-Remez. Todos implementados en SciPy.Signal

**d)** Evalúe el rendimiento de los filtros que haya diseñado:

1. Verifique que filtra las señales interferentes.
2. Verifique que es inocuo en las zonas donde no hay interferentes.

"""


# %% Import and directives

import numpy as np
import cmath as cm

import matplotlib.pyplot as plt
import matplotlib.patches as ptch
import matplotlib.gridspec as grd
from matplotlib.widgets import CheckButtons
import matplotlib.colors as mcolors
#!%matplotlib qt

import scipy.signal as sig
import scipy.stats as sta
import scipy.io as sio

from collections import Counter
import colorsys

# %% General Defs 

def undB (dB):
    return 10**(dB/10)

def dB (x):
    return 10*np.log10(x)

#%% [markdown]
"""
## Definiciones

funciones que voy a usar mas adelante para graficar las transferencias, (Modulo y fase, retardo, polos y ceros) de forma interactiva
"""

# %%

def toMatrix(rows, dtype=complex):
  #Stack 1D arrays of different lengths into a matrix, padding with NaN.
  m = np.full((len(rows), max(len(r) for r in rows)), np.nan, dtype=dtype)
  for i, r in enumerate(rows):
    m[i, :len(r)] = r
  return m

def toneGradient(n, color='tab:blue', lmin=0.25, lmax=0.85):
  """n hex colors of the same tone as `color`, from light (lmax) to dark (lmin)."""
  r, g, b = mcolors.to_rgb(color)            # accepts names, hex, tuples
  h, l, s = colorsys.rgb_to_hls(r, g, b)
  return [mcolors.to_hex(colorsys.hls_to_rgb(h, li, s))
          for li in np.linspace(lmax, lmin, n)]

def plotFilt(FF, XX, delay, z, p, labels, limits, plant, colors=[]):
  #################################
  ## fft, dely, pzk
  #################################
  wp = plant[0]
  ws = plant[1]
  gpass = plant[2]
  gstop = plant[3]

    
  #################################
  ## get color list if not given
  #################################
  if (len(colors) == 0):
    prop_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    colors = [prop_colors[i % len(prop_colors)] for i in range(len(labels))]

  #################################
  ## sublots and gridspec
  #################################
  fig = plt.figure(figsize=(15, 10))  

  gs = grd.GridSpec(4, 2, figure=fig, width_ratios=[2, 1])  

  axAmp = fig.add_subplot(gs[0:2, 0])
  axDel = fig.add_subplot(gs[2:4, 0], sharex=axAmp)
  axPzs = fig.add_subplot(gs[1:3, 1])
  axLeg = fig.add_subplot(gs[0, 1])
  axLeg.axis('off') #Used to put legends outside of graphs

  axPha = axAmp.twinx() 

  artists = [[] for _ in labels]   # artists[i] = everything drawn for filter i

  #################################
  ## Plot Bode
  #################################
  for i, filt in enumerate(labels):
    artists[i] += axAmp.plot(FF[i,:], 20 * np.log10(np.abs(XX[i,:])), color=colors[i])
    artists[i] += axPha.plot(FF[i,:], np.unwrap(np.angle(XX[i,:])), ls='--', color=colors[i])
    artists[i] += axDel.plot(FF[i,:][:len(XX[i,:])-1], 1000*delay[i,:], color=colors[i])

  #################################
  ## plot limits
  #################################
  minf=limits[0]
  maxf=limits[1]
  ming=limits[2]
  maxg=limits[3]

  axAmp.set_xlim(minf, maxf)
  axAmp.set_ylim(ming, maxg)

  # max delay of each filter inside the visible frequency window (static)
  maxDel = np.full(len(labels), np.nan)
  minPha = np.full(len(labels), np.nan)
  maxPha = np.full(len(labels), np.nan)
  for i in range(len(labels)):
    f   = np.asarray(FF[i,:], dtype=float)
    pha = np.unwrap(np.angle(XX[i,:]))      # same data that is plotted
    d   = 1000*np.asarray(delay[i,:], dtype=float)

    visD = (f[:-1] >= minf) & (f[:-1] <= maxf) & np.isfinite(d)
    if np.any(visD):
      maxDel[i] = np.nanmax(d[visD])

    visP = (f >= minf) & (f <= maxf) & np.isfinite(pha)
    if np.any(visP):
      minPha[i] = np.nanmin(pha[visP])
      maxPha[i] = np.nanmax(pha[visP])

  def updateLims():
    # artists[i][2] is the delay line of filter i (3rd plot call in the Bode loop)
    shown = np.array([artists[i][2].get_visible() for i in range(len(labels))])
    if not shown.any() or np.all(np.isnan(maxDel[shown])):
      return

    #delay
    maxd = np.nanmax(maxDel[shown]) 
    axDel.set_ylim(-0.2 * maxd, maxd * 1.1)

    #phase
    if not np.all(np.isnan(minPha[shown])):
      lo = np.nanmin(minPha[shown])
      hi = np.nanmax(maxPha[shown])
      pad = 0.05 * (hi - lo) if hi > lo else 1.0
      axPha.set_ylim(lo - pad, hi + pad)

  updateLims()

  #################################
  ## axlines and patch hatch
  #################################
  boxes = []   # (xmin, xmax, ymin, ymax) of every forbidden region

  def addBox(x, y, w, h):
    axAmp.add_patch(ptch.Rectangle((x, y), w, h,
                         facecolor='k', alpha=0.2, hatch='x',
                         edgecolor='k', lw=1.5))
    # widths/heights can be negative, so normalise the bounds
    boxes.append((min(x, x + w), max(x, x + w),
                  min(y, y + h), max(y, y + h)))

  if(len(ws) == 1):
    if(wp < ws): #lowpass
      addBox(wp, -gpass, minf-wp, ming+gpass)
      addBox(ws, -gstop, maxf-ws, maxg+gstop)

    if(ws < wp): #highpass
      addBox(wp, -gpass, maxf-wp, maxg+gpass)
      addBox(ws, -gstop, minf-ws, ming+gstop)

  if(len(ws) == 2):
    if(wp[0] < ws[0]): #bandstop
      addBox(wp[0], -gpass, minf-wp[0], ming+gpass)
      addBox(ws[0], -gstop, ws[1]-ws[0], maxg+gstop)
      addBox(wp[1], -gpass, maxf-wp[1], ming+gpass)

    if(ws[0] < wp[0]): #bandpass
      addBox(ws[0], -gstop, minf-ws[0], maxg+gstop)
      addBox(wp[0], -gpass, wp[1]-wp[0], ming+gpass)
      addBox(ws[1], -gstop, maxf-ws[1], maxg+gstop)

  axPzs.axhline(0, color='gray', lw=0.5)
  axPzs.axvline(0, color='gray', lw=0.5)  

  #################################
  ## red x where a curve touches a forbidden box
  #################################  
  errorCounts = np.zeros(len(labels), dtype=int)

  for i, filt in enumerate(labels):
    f = FF[i,:]
    with np.errstate(divide='ignore'):
      mag = 20 * np.log10(np.abs(XX[i,:]))

    inside = np.zeros(len(f), dtype=bool)
    for (x0, x1, y0, y1) in boxes:
      inside |= (f >= x0) & (f <= x1) & (mag >= y0) & (mag <= y1)

    # first and last sample of each contiguous run inside a box
    edges = np.diff(np.concatenate(([0], inside.astype(int), [0])))
    starts = np.flatnonzero(edges == 1)
    ends   = np.flatnonzero(edges == -1) - 1
    idx = np.unique(np.concatenate((starts, ends)))

    errorCounts[i] = len(idx)
    artists[i] += axAmp.plot(f[idx], mag[idx], 'x', color=colors[i], ms=8, mew=2, zorder=5)

  #################################
  ## Plot pzk
  #################################
  theta = np.linspace(0, 2 * np.pi, 400)
  names = []
  axPzs.plot(np.cos(theta), np.sin(theta), 'k--', lw=1) 
  
  for i, filt in enumerate(labels):
    zi = z[i][~np.isnan(z[i])]     # drop padding
    pk = p[i][~np.isnan(p[i])]
    names.append(f'{filt} (Ord={len(pk)}; {errorCounts[i]} Errors)')

    artists[i] += axPzs.plot(zi.real, zi.imag, 'o', mfc='none', ms=9, color=colors[i])
    artists[i] += axPzs.plot(pk.real, pk.imag, 'x', ms=9, mew=2, color=colors[i])
    for val, n in Counter(np.round(zi, 6)).items():
      if n > 1:
        artists[i].append(axPzs.annotate(f'{n}z', (val.real, val.imag), textcoords='offset points', xytext=(10, 10*i), color=colors[i]))
    for val, n in Counter(np.round(pk, 6)).items():
      if n > 1:
        artists[i].append(axPzs.annotate(f'{n}p', (val.real, val.imag), textcoords='offset points', xytext=(10, -10*i), color=colors[i]))

  #################################
  ## labels, grid, title
  #################################
  axAmp.set_ylabel('Magnitud [dB]')
  axPha.set_ylabel('Phase [rad]')
  axDel.set_xlabel('Freq [Hz]')
  axDel.set_ylabel('Delay [ms]')  

  axAmp.set_xscale('log')

  axDel.grid(True, which='both', alpha=0.4)
  axAmp.grid(True, which='both', alpha=0.4)
  axPzs.grid(True, alpha=0.4) 

  axAmp.set_title('Bodes')
  axPzs.set_title('Diagramas de Polos y ceros')

  #################################
  ## Checkboxes
  #################################
  axLeg.set_title('Filter type')
  chk = CheckButtons(axLeg, names, [True] * len(names),
                     check_props={'facecolor': colors[:len(names)]},
                     frame_props={'edgecolor': colors[:len(names)]})
  for txt, c in zip(chk.labels, colors):
    txt.set_color(c)

  #################################
  ## Animate and show
  #################################
  def toggle(label):
    i = names.index(label)
    for art in artists[i]:
      art.set_visible(not art.get_visible())
    updateLims()
    fig.canvas.draw_idle()

  chk.on_clicked(toggle)
  fig._chk = chk      # keep a reference, or the widget is garbage collected and stops responding

  plt.tight_layout()
  plt.show()

def plotSOS(sos, labels, fs, plant, worN):
  wp = plant[0]
  ws = plant[1]
  gpass = plant[2]
  gstop = plant[3]

  FF, XX, delay, z, p = [], [], [], [], []

  for filt in labels:
    ffi, xxi = sig.freqz_sos(sos[filt], worN=worN, fs=fs)
    phi = np.unwrap(np.angle(xxi))
    di = -np.diff(phi) / np.diff(2*np.pi*ffi)
    if not np.isfinite(sos[filt]).all():
      zi, pi, ki = sig.iirdesign(wp=wp, ws=ws, gpass=gpass, gstop=gstop, analog=False, ftype=filt, output='zpk', fs=fs)
    else:
      zi, pi, ki = sig.sos2zpk(sos[filt])

    FF.append(ffi)
    XX.append(xxi)
    delay.append(di)
    z.append(zi)
    p.append(pi)

  return FF, XX, delay, z, p

def plotFIR(firs, labels, fs, worN):

  FF, XX, delay, z, p, k = [], [], [], [], [], []

  for win in labels:
    ffi, xxi = sig.freqz(firs[win], a=1, worN=worN, fs=fs)
    phi = np.unwrap(np.angle(xxi))
    di = -np.diff(phi) / np.diff(2*np.pi*ffi)

    FF.append(ffi)
    XX.append(xxi)
    delay.append(di)
    z.append(np.roots(firs[win]))              # zeros: roots of the tap polynomial
    p.append(np.zeros(len(firs[win]) - 1))     # poles: all at z = 0

  return FF, XX, delay, z, p

#%% [markdown]
"""
## ECG y plantilla

Cargo el ecg a analizar y determino la frecuencia de corte de la plantilla en base al trabajo realizadop en la ts6

"""
  
#%%

##################
# Lectura de ECG #
##################

fs_ecg = 1000 # Hz

mat_struct = sio.loadmat('./ECG_TP4.mat')

ecg_one_lead = (mat_struct['ecg_lead']*1.0).flatten()
N = len(ecg_one_lead)

hb_1 = mat_struct['heartbeat_pattern1']
hb_2 = mat_struct['heartbeat_pattern2']

wp=[1, 35]
ws=[0.4, 50]
gpass=1
gstop=40


#%% [markdown]
#%%
"""
## Cargo la funcion a analizar

y diseño algunos filtros SOS y FIR de prueba.

"""

#%%

colors=['red', 'blue', 'chartreuse', 'purple', 'orange', 'hotpink', 'teal', 'slategray']

"""
IIR
"""

sos = {}
filters=['butter', 'cheby1', 'cheby2', 'ellip']

for i, filt in enumerate(filters):
  sos[filt] = sig.iirdesign(wp=wp, ws=ws, gpass=gpass, gstop=gstop, analog=False, ftype=filt, output='sos', fs=fs_ecg)

"""
FIR
"""

firs = {}
windows=['boxcar', 'hamming']

taps = 2501

freq_win = [0., ws[0], wp[0], wp[1], wp[1]+1, fs_ecg/2]
gain_win = [ 0,     0,     1,     1,       0,        0]

for i, win in enumerate(windows):
  firs[win] = sig.firwin2(taps, freq_win, gain_win, window=win, fs=fs_ecg)
  
fff, xxf, df, zf, pf = plotFIR(firs=firs, labels=windows,
                              fs=fs_ecg, worN=2**18)

ffs, xxs, ds, zs, ps = plotSOS(sos=sos, labels=filters,
                              fs=fs_ecg, worN = 2**18,
                              plant=[wp, ws, gpass, gstop])

#plotFir and plotSos return lists of arrays, plot Filt expects matrices
plotFilt(FF=np.array(ffs+fff), XX=np.array(xxs+xxf), delay=np.array(ds+df), z=toMatrix(zs+zf), p=toMatrix(ps+pf), 
        labels=(filters+windows),
        limits=[0.05, 80, -50, 10],
        plant=[wp, ws, gpass, gstop],
        colors=colors[1:])

#%% [markdown]
"""

Los filtros IIR tienen fase no lineal en la banda de paso mientras que los FIR no consiguen adaptarse a la plantilla.

A continuacion realizo el filtrado de todos los filtros realizados

"""
#%%

ecg_filtered = {}
for i, filt in enumerate(filters):
  ecg_filtered[i] = sig.sosfilt(sos[filt], ecg_one_lead)

for i, win in enumerate(windows):
  ecg_filtered[(i+len(filters))] = sig.lfilter(firs[win], 1, ecg_one_lead)

tt = np.arange(len(ecg_one_lead)) * 1/fs_ecg

#################################
## sublots and gridspec
#################################
fig = plt.figure(figsize=(15, 10))  
gs = grd.GridSpec(1, 1, figure=fig) #, width_ratios=[2, 1])  
axEcg = fig.add_subplot(gs[0, 0])

#################################
## plot
#################################
axEcg.plot(tt, ecg_one_lead, color='red', label='none')
for i, f in enumerate(filters+windows):
  axEcg.plot(tt, ecg_filtered[i], color=colors[i+1], label=(filters+windows)[i])

#################################
## labels, grid, title, legends
#################################
axEcg.set_ylabel('A')
axEcg.set_xlabel('Tiempo [s]')

axEcg.grid(True, which='both', alpha=0.4)
axEcg.grid(True, which='both', alpha=0.4)
axEcg.grid(True, alpha=0.4) 

axEcg.set_xlim(4.000, 5.500) #zoomeo una region de interes

axEcg.set_title('Ecg con y sin filtrar')
axEcg.legend(loc='lower right') 

#################################
## show
#################################
plt.tight_layout()
plt.show()



#%% [markdown]
"""
puede notarse la forma en la que los filtros IIR deforman la señal por la fase no constante, junto con el retardo causado en los filtros FIR.
Ambos problemas pueden solucionarse utilizando filtfilt, pero en un escenario de filtrado en tiempo real, la deformacion de fase de los filtros IIR es un problema.

"""

#%%

ecg_filtered = {}
for i, filt in enumerate(filters):
  ecg_filtered[i] = sig.sosfiltfilt(sos[filt], ecg_one_lead)

for i, win in enumerate(windows):
  ecg_filtered[(i+len(filters))] = sig.filtfilt(firs[win], 1, ecg_one_lead)

tt = np.arange(len(ecg_one_lead)) * 1/fs_ecg

#################################
## sublots and gridspec
#################################
fig = plt.figure(figsize=(15, 10))  
gs = grd.GridSpec(1, 1, figure=fig) #, width_ratios=[2, 1])  
axEcg = fig.add_subplot(gs[0, 0])

#################################
## plot
#################################
axEcg.plot(tt, ecg_one_lead, color='red', label='none')
for i, f in enumerate(filters+windows):
  axEcg.plot(tt, ecg_filtered[i], color=colors[i+1], label=(filters+windows)[i])

#################################
## labels, grid, title, legends
#################################
axEcg.set_ylabel('A')
axEcg.set_xlabel('Tiempo [s]')

axEcg.grid(True, which='both', alpha=0.4)
axEcg.grid(True, which='both', alpha=0.4)
axEcg.grid(True, alpha=0.4) 

axEcg.set_xlim(4.000, 5.500) #zoomeo una region de interes

axEcg.set_title('Ecg con y sin filtrar')
axEcg.legend(loc='lower right') 

#################################
## show
#################################
plt.tight_layout()
plt.show()


#%% [markdown]
"""

## Mejorando el diseño de los filtros FIR

itero el siguiente bloque ajustando los deltas de frecuencia y probando varios valores de taps para cada set para intentar ajustar los firs

"""

#%%

taps = np.arange(501, 5001, 1000)

firsb = {}
firsh = {}

freq_win = [0., ws[0]+0.2, wp[0]-0.2, wp[1], ws[1]+4, fs_ecg/2]
gain_win = [ 0,         0,         1,     1,       0,        0]

colorsb = toneGradient(len(taps), color='tab:blue', lmin=0.25, lmax=0.85)
colorsh = toneGradient(len(taps), color='tab:red', lmin=0.25, lmax=0.85)

labelsb = [f'boxcar, {t}taps' for t in taps]
labelsh = [f'hamming, {t}taps' for t in taps]

for i, tap in enumerate(taps):
  firsb[tap] = sig.firwin2(tap, freq_win, gain_win, window='boxcar', fs=fs_ecg)

for i, tap in enumerate(taps):
  firsh[tap] = sig.firwin2(tap, freq_win, gain_win, window='hamming', fs=fs_ecg)
  
ffb, xxb, db, zb, pb = plotFIR(firs=firsb, labels=taps,
                              fs=fs_ecg, worN=2**18)

ffh, xxh, dh, zh, ph = plotFIR(firs=firsh, labels=taps,
                              fs=fs_ecg, worN=2**18)

#plotFir and plotSos return lists of arrays, plot Filt expects matrices
plotFilt(FF=np.array(ffb+ffh), XX=np.array(xxb+xxh), delay=np.array(db+dh), z=toMatrix(zb+zh), p=toMatrix(pb+ph), 
        labels=(labelsb+labelsh),
        limits=[0.05, 80, -50, 10],
        plant=[wp, ws, gpass, gstop],
        colors=(colorsb+colorsh))

#%% [markdown]
"""
de estas transferencias tomamos un valor de taps y ajustes para usar para los firs por metodo de ventana, 4501 taps para ambas, si bien no pasan la plantilla, se acomodan lo suficiente.

Repito un proceso iterativo similar para el metodo de minimos cuadrados

"""

#%%

firsls = {}

taps = np.arange(501, 5001, 1000)

bands   = [ 0, ws[0], ws[0], wp[0], wp[0], wp[1], wp[1], ws[1], ws[1], fs_ecg/2]
gains =   [ 0,     0,     1,     1,     1,     1,     0,     0,     0,        0]
weights = [      100,          0.1,            1,          0.1,             100]

labelsls = [f'{t}taps' for t in taps]

for i, tap in enumerate(taps):
  firsls[tap] = sig.firls(tap, bands, gains, weight=weights, fs=fs_ecg)

fff, xxf, df, zf, pf = plotFIR(firs=firsls, labels=taps,
                              fs=fs_ecg, worN=2**18)

#%%
plotFilt(FF=np.array(fff), XX=np.array(xxf), delay=np.array(df), z=toMatrix(zf), p=toMatrix(pf), 
        labels=labelsls,
        limits=[0.05, 80, -50, 10],
        plant=[wp, ws, gpass, gstop],
        colors=colors)


#%% [markdown]
"""
Finalmente, ensamblo todos los filtros diseñados

"""
#%%

firsdef = {}

labelsfirs=['boxcar-4501-taps','hamming-4501-taps','least-squares']
firsdef['boxcar-4501-taps']   = firsb [4501]
firsdef['hamming-4501-taps']  = firsh [4501]
firsdef['least-squares']      = firsls[2501]

fffdef, xxfdef, dfdef, zfdef, pfdef = plotFIR(firs=firsdef, labels=labelsfirs,
                              fs=fs_ecg, worN=2**18)

#%%

plotFilt(FF=np.array(ffs+fffdef), XX=np.array(xxs+xxfdef), delay=np.array(ds+dfdef), z=toMatrix(zs+zfdef), p=toMatrix(ps+pfdef), 
        labels=(filters+labelsfirs),
        limits=[0.05, 80, -50, 10],
        plant=[wp, ws, gpass, gstop],
        colors=colors[1:])


#%% [markdown]
"""
## Uso de los filtros 

Testeo los filtros con y sin filtfilt, para comparar el efecto de la fase. 
"""
#%%

ecg_filtered = {}
for i, filt in enumerate(filters):
  ecg_filtered[i] = sig.sosfilt(sos[filt], ecg_one_lead)

for i, fir in enumerate(labelsfirs):
  ecg_filtered[(i+len(filters))] = sig.lfilter(firsdef[fir], 1, ecg_one_lead)

ecg_filtfiltered = {}
for i, filt in enumerate(filters):
  ecg_filtfiltered[i] = sig.sosfiltfilt(sos[filt], ecg_one_lead)

for i, win in enumerate(labelsfirs):
  ecg_filtfiltered[(i+len(filters))] = sig.filtfilt(firsdef[fir], 1, ecg_one_lead)

tt = np.arange(len(ecg_one_lead)) * 1/fs_ecg
tt_corr = [
  0, #butter
  0, #cheby1
  0, #cheby2
  0, #ellip
  2.250, #boxcar
  2.250, #hamming
  1.250, #ls
]


#%%

#################################
## sublots and gridspec
#################################
fig = plt.figure(figsize=(15, 10))
gs = grd.GridSpec(2, 2, figure=fig, width_ratios=[5, 1])
axFil    = fig.add_subplot(gs[0, 0])
axFilFil = fig.add_subplot(gs[1, 0], sharex=axFil)
axChk    = fig.add_subplot(gs[:, 1])      # checkboxes replace the legends

#################################
## plot
#################################
names = ['none'] + filters + labelsfirs
artists = [[] for _ in names]             # artists[j] = lines of signal j on both subplots

artists[0] += axFil.plot(tt, ecg_one_lead, color=colors[0])
artists[0] += axFilFil.plot(tt, ecg_one_lead, color=colors[0])

for i, f in enumerate(filters + labelsfirs):
  artists[i+1] += axFil.plot(tt - tt_corr[i], ecg_filtered[i], color=colors[i+1])
  artists[i+1] += axFilFil.plot(tt, ecg_filtfiltered[i], color=colors[i+1])

#################################
## labels, grid, title
#################################
axFil.set_ylabel('A')
axFil.set_xlabel('Tiempo [s]')
axFil.set_title('Ecg con y sin filtrar, simulacion de tiempo real')
axFil.grid(True, which='both', alpha=0.4)

axFilFil.set_ylabel('A')
axFilFil.set_xlabel('Tiempo [s]')
axFilFil.set_title('Ecg con y sin filtrar, filtrado bidireccional')
axFilFil.grid(True, which='both', alpha=0.4)

axFil.set_xlim(4.000, 5.500)              # zoom on a region of interest (shared with axFilFil)

#################################
## checkboxes
#################################
axChk.set_title('Signal')
chk = CheckButtons(axChk, names, [True] * len(names),
                   check_props={'facecolor': colors[:len(names)]},
                   frame_props={'edgecolor': colors[:len(names)]})
for txt, c in zip(chk.labels, colors):
  txt.set_color(c)

def toggle(label):
  j = names.index(label)
  for art in artists[j]:
    art.set_visible(not art.get_visible())
  fig.canvas.draw_idle()

chk.on_clicked(toggle)
fig._chk = chk                            # keep a reference so the widget keeps responding

#################################
## show
#################################
plt.tight_layout()
plt.show()

#%% [Markdown]
"""

En los filtrados bidireccionales podemos ver que todos los filtros tienen perfomances comparables, todos eliminan la linea de base y perturbaciones de mayor frecuencia. con Cheb1 y ellip tienen una sobreatenuacion, y generan una pequeña perturbacion despues del pico R. Esto tiene sentido, ya que estos dos son los filtros que tienen mayor ripple en la banda de paso, mietras que el resto se ajustarian a una plantilla con un gain de paso mas exigente que el utilizado

Viendo ahora los filtrados unidireccionales, los filtros iir resultan mucho peores. De estos el peor es el butter, donde la distorcion es maxima, invirtiendo el pico, ensanchandolo, y moviendo parte de la potencia al segmento st. El filtro cheby1 es el segundo peor, seguido del resto de los filtros iir. Se nota que dentro de estos filtros mayor desenvolvimiento de fase en la banda de paso. Los filtros FIR resultan menos distorsivos, a costa de un orden muchisimo mas elevado, requiriendo mayor overhead de procesamiento. De los filtros FIR, el filtro diseñado por el metodo de minimos cuadrados presenta un muy pequeña en el segmenteo ST, la cual no es observable en los otros filtros FIR. Este efecto es muy menor, y a cambio este filtro tiene casi la mitad de ceros, por lo tanto aproximadamente la mitad de latencia y requerimiento de memoria, este efecto podria ser aceptable. Ese efecto de ringing puede deberse a que en la banda de transicion el filtro l-s tiene picos de delay donde la atenuacion no es sufientemente fuerte como para que su efecto completamente despreciable



"""