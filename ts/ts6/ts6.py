# %% [markdown]
"""
En el repositorio PDStestbench encontrará tres tipos de señales registradas:

- **Electrocardiograma (ECG).** En el archivo **ECG_TP4.mat** encontrará un registro electrocardiográfico (ECG) registrado durante una prueba de esfuerzo, junto con una serie de variables descriptas más abajo.
- **Pletismografía (PPG).** El archivo PPG.csv contiene una señal registrada en reposo de un estudiante de la materia que ha donado su registro para esta actividad.
- **Audio**. Tres registros en los que el profesor pronuncia una frase, y otros dos en los que se silba una melodía muy conocida.

Los detalles de cómo acceder a dichos registros los pueden encontrar en lectura_sigs.py

Se pide:

**1)** Realizar la estimación de la densidad espectral de potencia (PSD) de cada señal mediante alguno de los métodos vistos en clase (Periodograma ventaneado, Welch, Blackman-Tukey).

**2)** Realice una estimación del ancho de banda de cada señal y presente los resultados en un tabla para facilitar la comparación.
Bonus:

-  Proponga algún tipo de señal que no haya sido analizada y repita el análisis. No olvide explicar su origen y cómo fue digitalizada.

"""

# %% Import and directives

import numpy as np
import cmath as cm
import matplotlib.pyplot as plt
import matplotlib.patches as ptch

import scipy.signal as sig
import scipy.stats as ssta
import scipy.io as sio
from scipy.io.wavfile import write

#!%matplotlib qt

# %% [markdown]
"""
## Inicio del codigo
"""

# %% General Defs 

def undB (dB):
    return 10**(dB/10)

def dB (x):
    return 10*np.log10(x)

# %% 

j = complex(0, 1)

#Params Generales 
fs = 2*np.pi      #500Hz de BW
ts = 1/fs
N = 1000        #DeltaF = 1Hz; norm
df = fs/N
dt = 1/df

#
vfs = 1.65
B = 6

#Params func 
vmax = 1.4
dc = 0.          
ff = 5
ph = 0.
snr = 30

#%% [markdown]
"""
### Lectura de pletismografia

Tomo la lectura de pdstestbench

"""

# %% Func Defs 



####################################
# Lectura de pletismografía (PPG)  #
####################################

fs_ppg = 400 # Hz

##################
## PPG con ruido
##################

# # Cargar el archivo CSV como un array de NumPy
ppg = np.genfromtxt('PPG.csv', delimiter=',', skip_header=1)  # Omitir la cabecera si existe

#%% [markdown]
"""
### Seleccion del numero de ventanas

El numero de ventanas es una relacion de compromiso entre resolucion espectral y varianza. Por ese motivo primero tomo numeros de ventanas incremetales para decidir el numero que resulte mas conveniente

"""

# %% 
xx = ppg

ks  = 2**(np.arange(6) + 1)
maxLen  = (len(xx) // np.min(ks)) // 2 + 1        # longest FF/PXX

FF  = np.full((len(ks), maxLen), np.nan)
PXX = np.full((len(ks), maxLen), np.nan)

for i, k in enumerate(ks):
  nps = len(xx) // k
  FF[i, :(nps//2)+1], PXX[i, :(nps//2)+1] = sig.welch(xx, fs_ppg, nperseg=nps, noverlap=nps//2)

# %% 
fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(1, 1, 1)

prop_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
colors = [prop_colors[i % len(prop_colors)] for i in range(len(ks))]

for i, k in enumerate(ks):
  ax.plot(FF[i,:], abs(PXX[i,:]), '-', lw=0.7, alpha=0.4, label=f'{k} ventanas', color=colors[i])

plt.yscale('log')

plt.tight_layout()
plt.legend()
plt.show()


#%% [markdown]
"""

Determino que 16 es un numero adecuado de ventanas, repito con ese unico valor de ventanas y represento de forma no logaritmica para poder ver mas facilmente el area de la señal
Para buscar el ancho de banda planteo el 98% de la potencia como theshold

"""

# %% 

ks  = 16
maxLen  = len(xx) // 2 + 1        # longest FF/PXX
thresh = 0.98

nps = len(xx) // ks
FF, PXX = sig.welch(xx, fs_ppg, nperseg=nps, noverlap=nps//2)

acc = np.cumsum(PXX)
i = np.argmax(acc >= thresh * acc[-1])

# %% 
fig2 = plt.figure(figsize=(10, 8))

ax2 = fig2.add_subplot(1, 1, 1)

ax2.plot(FF, abs(PXX), '-', lw=1, alpha=0.4)
ax2.axvline(FF[i], color='black', ls='--', lw=1, label=f'{thresh*100:.0f}% de la potencia: {FF[i]:.2f} Hz')

plt.tight_layout()
ax2.legend()
plt.show()


#%% [markdown]
"""
### Seleccion del numero de ventanas

El numero de ventanas es una relacion de compromiso entre resolucion espectral y varianza. Por ese motivo primero tomo numeros de ventanas incremetales para decidir el numero que resulte mas conveniente

"""

#%%

##################
# Lectura de ECG #
##################

fs_ecg = 1000 # Hz
ecg_one_lead = np.load('ecg_sin_ruido.npy')

# %% 
xx = ecg_one_lead

ks  = 2**(np.arange(6) + 1)
maxLen  = (len(xx) // np.min(ks)) // 2 + 1        # longest FF/PXX

FF  = np.full((len(ks), maxLen), np.nan)
PXX = np.full((len(ks), maxLen), np.nan)

for i, k in enumerate(ks):
  nps = len(xx) // k
  FF[i, :(nps//2)+1], PXX[i, :(nps//2)+1] = sig.welch(xx, fs_ppg, nperseg=nps, noverlap=nps//2)

# %% 
fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(1, 1, 1)

prop_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
colors = [prop_colors[i % len(prop_colors)] for i in range(len(ks))]

for i, k in enumerate(ks):
  ax.plot(FF[i,:], abs(PXX[i,:]), '-', lw=0.7, alpha=0.4, label=f'{k} ventanas', color=colors[i])

plt.yscale('log')

plt.tight_layout()
plt.legend()
plt.show()

#%%

ks  = 8
maxLen  = len(xx) // 2 + 1        # longest FF/PXX
thresh = 0.98

nps = len(xx) // ks
FF, PXX = sig.welch(xx, fs_ppg, nperseg=nps, noverlap=nps//2)

acc = np.cumsum(PXX)
i = np.argmax(acc >= thresh * acc[-1])

#%%
fig2 = plt.figure(figsize=(10, 8))

ax2 = fig2.add_subplot(1, 1, 1)

ax2.plot(FF, abs(PXX), '-', lw=1, alpha=0.4)
ax2.axvline(FF[i], color='black', ls='--', lw=1, label=f'{thresh*100:.0f}% de la potencia: {FF[i]:.2f} Hz')

plt.tight_layout()
ax2.legend()
plt.show()



#%% [markdown]
"""
### Seleccion del numero de ventanas

El numero de ventanas es una relacion de compromiso entre resolucion espectral y varianza. Por ese motivo primero tomo numeros de ventanas incremetales para decidir el numero que resulte mas conveniente

"""
#%%

####################
# Lectura de audio #
####################

# Cargar el archivo CSV como un array de NumPy
fs_audio, wav_data = sio.wavfile.read('la cucaracha.wav')

# %% 
xx = wav_data

ks  = 2**(np.arange(6) + 1)
maxLen  = (len(xx) // np.min(ks)) // 2 + 1        # longest FF/PXX

FF  = np.full((len(ks), maxLen), np.nan)
PXX = np.full((len(ks), maxLen), np.nan)

for i, k in enumerate(ks):
  nps = len(xx) // k
  FF[i, :(nps//2)+1], PXX[i, :(nps//2)+1] = sig.welch(xx, fs_ppg, nperseg=nps, noverlap=nps//2)

# %% 
fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(1, 1, 1)

prop_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
colors = [prop_colors[i % len(prop_colors)] for i in range(len(ks))]

for i, k in enumerate(ks):
  ax.plot(FF[i,:], abs(PXX[i,:]), '-', lw=0.7, alpha=0.4, label=f'{k} ventanas', color=colors[i])

plt.yscale('log')

plt.tight_layout()
plt.legend()
plt.show()

#%%

ks  = 8
maxLen  = len(xx) // 2 + 1        # longest FF/PXX
threshL = 0.99
threshH = 0.99

nps = len(xx) // ks
FF, PXX = sig.welch(xx, fs_ppg, nperseg=nps, noverlap=nps//2)

acc = np.cumsum(PXX)
iH = np.argmax(acc >= threshH * acc[-1])
iL = np.argmin(acc <= (1-threshL) * acc[-1])

#%%
fig2 = plt.figure(figsize=(10, 8))

ax2 = fig2.add_subplot(1, 1, 1)

ax2.plot(FF, abs(PXX), '-', lw=1, alpha=0.4)
ax2.axvline(FF[iH], color='black', ls='--', lw=1, label=f'{thresh*100:.0f}% de la potencia: de {FF[iL]:.2f} Hz a {FF[iH]:.2f} Hz')
ax2.axvline(FF[iL], color='black', ls='--', lw=1)

plt.tight_layout()
ax2.legend()
plt.show()

# %%
