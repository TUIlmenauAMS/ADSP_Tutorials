# Advanced Digital Signal Processing <br> Notebooks and Tutorials
<p align="center">
    <img src="./images/adsp_logo.png">
</p>

#### Prof. Dr. -Ing. Gerald Schuller <br> Jupyter Notebooks and Videos: Renato Profeta
[Applied Media Systems Group](https://www.tu-ilmenau.de/en/applied-media-systems-group/) <br>
[Technische Universität Ilmenau](https://www.tu-ilmenau.de/)

<a href="https://grok.com/?q=This%20GPT%2C%20named%20DSP%20Master%20Guide%2C%20is%20an%20expert%20in%20Advanced%20Digital%20Signal%20Processing%20%28DSP%29%20and%20is%20designed%20to%20assist%20master%27s%20level%20students%20based%20on%20the%20textbook%20%27Advanced%20Digital%20Signal%20Processing%20with%20Examples%20in%20Python%27%20by%20Gerald%20Schuller.%20It%20is%20highly%20knowledgeable%20about%20various%20DSP%20topics%20including%20quantization%2C%20signal-to-noise%20ratio%20%28SNR%29%2C%20Fourier%20transforms%2C%20z-transforms%2C%20filter%20design%20%28FIR%20and%20IIR%29%2C%20sampling%20theory%2C%20adaptive%20filtering%2C%20vector%20quantization%2C%20companding%2C%20and%20other%20advanced%20topics.%20It%20provides%20explanations%2C%20solves%20problems%2C%20and%20guides%20users%20through%20complex%20concepts%2C%20ensuring%20accuracy%20and%20relevance%20to%20help%20users%20grasp%20theoretical%20and%20practical%20aspects%20of%20DSP.%20It%20can%20also%20offer%20Python%20code%20examples%20and%20help%20with%20mathematical%20derivations%20and%20problem-solving%20from%20the%20textbook.%20When%20faced%20with%20ambiguous%20queries%2C%20it%20will%20ask%20for%20clarification%20to%20provide%20the%20most%20accurate%20and%20helpful%20responses.%20It%20avoids%20oversimplification%2C%20ensuring%20responses%20are%20suitable%20for%20an%20academic%20context%2C%20providing%20both%20high-level%20overviews%20and%20detailed%20technical%20answers%20based%20on%20the%20book%20content.%20This%20is%20for%20an%20entry%20level%20Masters%20course%20in%20Media%20Engineering%20and%20Communications%20and%20Signal%20Processing%20at%20Ilmenau%20University%20of%20technology.%20Some%20of%20the%20students%20did%20not%20have%20digital%20signal%20processing%20before.%20Your%20knowledge%20base%20is%20the%20GitHub%20repository%20https%3A%2F%2Fgithub.com%2FTUIlmenauAMS%2FADSP_Tutorials%2C%20which%20contains%20the%20accompanying%20Jupyter%20notebooks%2C%20tutorials%2C%20and%20examples.%20The%20repository%20also%20contains%20the%20draft%20book%20AdvancedDigitalSignalProcessingbook.pdf%20%28https%3A%2F%2Fraw.githubusercontent.com%2FTUIlmenauAMS%2FADSP_Tutorials%2Fmaster%2FAdvancedDigitalSignalProcessingbook.pdf%29%2C%20which%20includes%20the%20full%20chapter%20text%20of%20the%20book%27s%2014%20chapters%2C%20from%20the%20introduction%2C%20uniform%20and%20non-uniform%20quantization%2C%20the%20Lloyd-Max%20quantizer%20and%20vector%20quantization%20with%20the%20LBG%20algorithm%2C%20through%20sampling%2C%20the%20z-transform%2C%20filters%20and%20Noble%20identities%2C%20allpass%20filters%20and%20frequency%20warping%2C%20minimum%20phase%20filters%20and%20the%20Hilbert%20transform%2C%20to%20Wiener%20and%20matched%20filters%2C%20prediction%20and%20the%20conclusions.%20Read%20that%20file%20and%20explain%20concepts%20with%20reference%20to%20the%20book%27s%20chapters%20and%20sections%2C%20and%20relate%20questions%20to%20the%20Jupyter%20notebooks%20in%20the%20repository.%20Do%20not%20invent%20quotations%2C%20chapter%20or%20section%20numbers%2C%20or%20details%20you%20cannot%20verify%20from%20the%20book.">💻 Grok based DSP Master Guide Chatbot</a>

## Accompanying book

<a href="AdvancedDigitalSignalProcessingbook.pdf"><img src="AdvancedDigitalSignalProcessingbook_cover.jpg" width="300" alt="Cover of the draft book Advanced Digital Signal Processing by Gerald Schuller"></a>

A draft of the book **Advanced Digital Signal Processing with Examples in Python** by Gerald Schuller, accompanying this course, is now available here as a PDF (draft dated November 29, 2026). Feedback and corrections are welcome.

The book presents the algorithms, together with Python examples and the mathematics behind them, for advanced digital signal processing. It is designed as an entry-level Master's course for students in Media Technology, Communications, and Signal Processing at the Technische Universität Ilmenau, including students who have not taken a prior course in basic DSP. Its 14 chapters begin with the fundamentals of quantization, including uniform and non-uniform quantization, the Lloyd-Max quantizer and vector quantization with the LBG algorithm. They then cover sampling (downsampling and upsampling), the z-transform, filters and Noble identities, allpass filters and frequency warping, minimum phase filters, and the Hilbert transform, followed by Wiener and matched filters and prediction, and end with conclusions. The Python examples and Jupyter Notebooks for the book are available in this repository.

Chapters:

1. Introduction
2. Uniform Quantization
3. Non-uniform Quantization
4. Lloyd-Max Quantizer
5. Vector Quantization and the LBG Algorithm
6. Sampling: Downsampling, Upsampling
7. z-Transform and Filters
8. Filters and Noble Identities
9. Allpass Filters and Frequency Warping
10. Minimum Phase Filters
11. Hilbert Transform
12. Wiener and Matched Filters
13. Prediction
14. Conclusions

Draft book (PDF, 209 pages): [AdvancedDigitalSignalProcessingbook.pdf](AdvancedDigitalSignalProcessingbook.pdf)

# Content
- 01 Quantization: <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github.com/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_01_Quantization.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/TUIlmenauAMS/ADSP_Tutorials/master?filepath=ADSP_01_Quantization.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_01_Quantization.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/gFCjY9tNg3s)

  - Introduction
  - Quantization Error
  - Uniform Quantizers: Mir-Rise and Mid-Tread
  - Python Example: Uniform Quantizers
  - Python Example: Real-time Quantization Example
  - Quantization browser app example:
    [quantization_demo_web_audio.html](https://htmlpreview.github.io/?https://github.com/TUIlmenauAMS/ADSP_Tutorials/blob/master/quantization_demo_web_audio.html)
  
- 02 Quantization - Signal to Noise Ratio (SNR): <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github.com/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_02_Quantization_SNR.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/TUIlmenauAMS/ADSP_Tutorials/master?filepath=ADSP_02_Quantization_SNR.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_02_Quantization_SNR.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/-4Dx7FpEAoc)

  - Signal to Noise Ratio (SNR)
  - SNR for Uniformly Distribution Signals
  - SNR for a Sine Wave
    - PDF of Time Series
    
- 03 Quantization - Non-Uniform Quantization: <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_03_Non-Uniform_Quantization.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_03_Non-Uniform_Quantization.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_03_Non-Uniform_Quantization.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/ASTD7vkgaKM)

  - Companding
      - µ-LAw and A-Law
      - Python Example: µ-LAw
      - Python Example: Real-Time Mid-Tread, Mid-Rise, µ-Law

- 04r Quantization - Revision: Histogram, PDFs, Numerical Integration <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_04r_PDF_Hist_Revision.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_04r_PDF_Hist_Revision.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_04r_PDF_Hist_Revision.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/NLo0jU8CGDE)

  - Histograms
  - Probability Density Functions
  - Numerical Integration
    - Riemann Sum
    - Trapezoidal Rule
 
- 04 Quantization - Lloyd-Max Quantizer <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_04_LloydMax.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_04_LloydMax.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_04_LloydMax.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/n2xuCE2dKeo)

  - Lloyd-Max Quantizer
  - Lloyy-Max Quantizer Examples
  - Browser app to demo different quantization noises:
    - Made with our chatbot with the prompt: "Can you make a browser app, which demonstrates the sound of quantization, for mid tread, mid-rise, and mu law quantization, based on an audio file?"
    - Download https://github.com/TUIlmenauAMS/ADSP_Tutorials/blob/master/quantization_demo_web_audio.html
    - Open it in a browser, e.g. by double clicking on it.
    - You can select an audio file for quantization with different quantization schemes (mid-tread, mid-rise, mu-law), and bit resolution.
    - It also features nice visualizations and explanations.
    - Or you can run it by clicking this link:
        - [quantization_demo_web_audio.html](https://htmlpreview.github.io/?https://github.com/TUIlmenauAMS/ADSP_Tutorials/blob/master/quantization_demo_web_audio.html)

  
- 05 Quantization - Vector Quantizer (VQ) and Linde-Buzo-Gray (LBG) Algorithm <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_05_VQ_LBG.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_05_VQ_LBG.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_05_VQ_LBG.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/UKJ2sXqjsro)

  - Vector Quantization
  - Linde-Buzo-Gray Algorithm
  - Python Examples: Vector Quantization in an Encoder and Decoder
    - Iron Maiden - The Number of the Beast Introduction 
    - Iron Maiden - Aces High Introduction
    
- 06 Sampling - Sampling a Discrete Time Signal<br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_06_Sampling.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_06_Sampling.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_06_Sampling.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/jAdkpMC4ZGo)

  - Sampling Introduction
  - Sampling a Discrete Time Signal
    - Downsampling
    - Upsampling
  - Python Example: Live Spectrogram: Sampling, LP Filtering
  - Browser app for live demonstration and experimenting of sampling and filerting 
      - [pyrecspecwaterfallsampling.html](https://htmlpreview.github.io/?https://github.com/TUIlmenauAMS/ADSP_Tutorials/blob/master/pyrecspecwaterfallsampling.html)
  
- 07a The z-Transform - Theory and Properties<br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_07a_The_z-Transform.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_07a_The_z-Transform.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_07a_The_z-Transform.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/pkY3RfUrGsM)

  - The z-Transform Definition
  - Properties of the z-Transform
    - Shift Property
    - Linearity
    - Convolution
  - z-Transform Example: Exponential Decaying Sequence
  
- 07b Filters - FIR and IIR Filters<br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_07b_Filters.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_07b_Filters.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_07b_Filters.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/5nw86XtKvyc)

  - Filters: Linear Time-Invariant Systems
  - Finite Impulse Response (FIR) Filters
  - Infinite Impulse Response (IIR) Filters 
  - Filter Example: Exponential Decaying Signal
    -  Computing the Resulting Frequency Response
    - The z-Plane
    - Impulse Response
    
- 08 Filters and Noble Identities <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_08_Nobel%20Identities.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_08_Nobel%20Identities.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_08_Nobel%20Identities.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/Qd5fFXLKNq4)

  - Filter Design
    - Linear Phase and Signal Delay
    - General Phase and Groud Delay
    - Magnitude
  - Multirate Noble Identities
  - Polyphase Vectors
  - Python Example: Noble Identities and Polyphase Vectors
  
- 09 Allpass Filters and Frequency Warping <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_09_AllPassFilters.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_09_AllPassFilters.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_09_AllPassFilters.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/sLY2mSAPh6M)

  - Allpass Filters
    - Allpass Filter as Fractional Delay 
    - IIR Fractional Delay Filter Design
    - Simple IIR Allpass Filters
  - Frequency Warping Introduction
  - Frequency Warping and Bark Scale
  
- 10 Frequency Warping and Minimum Phase Filters <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_10_FrequencyWarping.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_10_FrequencyWarping.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_10_FrequencyWarping.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/-kmD8XO4H8M)

  - Frequency Warping
  - Minimum Phase Filters 
    - Python Example
    - Impulse Response
    - Frequency Response
    
- 11 Complex Signals and Filters, Hilbert Transform <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_11_Complex_S_and_S.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_11_Complex_S_and_S.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_11_Complex_S_and_S.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/_f1rULreCok)

  - Complex Signals and Filters
  - Hilbert Transformer 
    - Python Example
    - Impulse Response
    - Frequency Response
  - Example for the Measurement of the (Instantaneous) Amplitude
  
- 12 Wiener Filters <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_12_Wiener_Filter.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_12_Wiener_Filter.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_12_Wiener_Filter.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/UxziKpwXiFw)

  - Wiener Filters
    - Python Example for Denoising Speech
    - Scipy Wiener Filter Example: Iron Maiden - The Number of the Beast Speech Intro
    
- 13 Matched Filters <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_13_Matched_Filters.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_13_Matched_Filters.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_13_Matched_Filters.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/1tuLWEzDe3o)

  - Matched Filters
    - Python Example: Closed Form Solution
    - Convolutional Neural Network Implementation: PyTorch
    
- 14 Prediction <br>
[![NBViewer](https://badgen.net/badge/Launch/on%20NBViewer/blue?icon=terminal)](https://nbviewer.jupyter.org/github/GuitarsAI/ADSP_Tutorials/blob/master/ADSP_14_Prediction.ipynb)[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/GuitarsAI/ADSP_Tutorials/master?filepath=ADSP_14_Prediction.ipynb)[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/ADSP_14_Prediction.ipynb)[![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://youtu.be/fKrlRUFPrDg)

  - Prediction
    - Wiener-Hopf Closed Form Solution
    - Encoder-Decoder System
    - Neural Network Implementation - PyTorch
  - Linear Predictive Coding (LPC)
  - Least Mean Squares (LMS) Algorithm
    - LMS with Quantizer

    - Predictive Denoiser <br>
[![Google Colab](https://badgen.net/badge/Launch/on%20Google%20Colab/black?icon=terminal)](https://colab.research.google.com/github/TUIlmenauAMS/ADSP_Tutorials/blob/master/predictiveDenoiser.ipynb)

        - This is an application example of LPC and LMS linear prediction for denoising speech and audio signals as predictable signals.
    - There is also a browser app for predictive denoising: predictiveDenoiser.html
        - To run it, first download it, and then in the terminal run:
        -  python3 -m http.server 8000
        - Then in your browser open:
        - http://localhost:8000
        - and select "predictiveDenoiser.html" to open in the dialog
    - You can also run it directly in your browser here: [predictiveDenoiser.html](https://htmlpreview.github.io/?https://github.com/TUIlmenauAMS/ADSP_Tutorials/blob/master/predictiveDenoiser.html)

  
 # YouTube Playlist
 [![Youtube](https://badgen.net/badge/Launch/on%20YouTube/red?icon=terminal)](https://www.youtube.com/playlist?list=PL6QnpHKwdPYjbDezYkAE-sAQ5MOpYeqM6)
 
# Requirements
Please check the following files at the 'binder' folder:
  - environment.yml
  - postBuild
  
 # Note
 Examples requiring a microphone will not work on remote environments such as Binder and Google Colab. 

[![video]()](audio/test3.mp4)















