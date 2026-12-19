"""Build the IEEE paper: paper/fbimpact_ieee.tex (IEEEtran, for submission) and paper/fbimpact_ieee.html (for the PDF).

    python paper/build_paper.py

Every number in the text comes from the verified run records (scripts/verify_results.py, results/analysis/*.csv).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paperlib import Doc  # noqa: E402

HERE = Path(__file__).resolve().parent

META = {
    "title": "Anticipating Falls from Skeletal Pose: A Pre-Registered, Held-Out-Domain Evaluation of Causal ST-GCN Warnings and Their Joint Evidence",
    "title_plain": "Anticipating Falls from Skeletal Pose: A Pre-Registered, Held-Out-Domain Evaluation of Causal ST-GCN Warnings and Their Joint Evidence",
    "running_head": "Sahoo: Anticipating Falls from Skeletal Pose",
    "authors_tex": (
        r"\IEEEauthorblockN{Aditya~Ayushman~Sahoo}"
        r"\IEEEauthorblockA{Department of Computational Intelligence\\School of Computing\\"
        r"SRM Institute of Science and Technology\\Kattankulathur -- 603203\\adityaasahoo@gmail.com}"
        r"\and"
        r"\IEEEauthorblockN{Kothai~G}"
        r"\IEEEauthorblockA{Department of Computational Intelligence\\School of Computing\\"
        r"Faculty of Engineering and Technology\\SRM Institute of Science and Technology\\Kattankulathur -- 603203}"
    ),
    "authors_html": (
        '<div class="au-block"><div class="an">Aditya Ayushman Sahoo</div><div class="aa">'
        'Department of Computational Intelligence<br>School of Computing<br><br>'
        'SRM Institute of Science and Technology<br>Kattankulathur &ndash; 603203<br>adityaasahoo@gmail.com</div></div>'
        '<div class="au-block"><div class="an">Kothai G</div><div class="aa">'
        'Department of Computational Intelligence<br>School of Computing<br>Faculty of Engineering and Technology<br>'
        'SRM Institute of Science and Technology<br>Kattankulathur &ndash; 603203</div></div>'
    ),
    "abstract": (
        "Pre-impact fall detection aims to raise a warning before the body reaches the ground, leaving time for a protective response such as an airbag or a call for help. "
        "Most evidence comes from wearable inertial sensors, and camera-based work is scarce and usually evaluated on windows cut at a fixed lead time rather than on streaming video. "
        "This paper studies fall anticipation from 2-D skeletal pose with a causal spatio-temporal graph convolutional network (ST-GCN) that outputs a per-frame imminence score, "
        "a threshold-and-persistence rule that issues warnings, and a deletion/insertion test of the joints named at each warning. "
        "Decision rules for all confirmatory comparisons were committed before the corresponding runs. "
        "On two public datasets of acted falls (UR Fall and Le2i; 200 clips, 129 falls), five-fold clip-independent evaluation gave a mean lead time of 0.41 to 0.49 s and pooled recall of 0.63 to 0.68, "
        "at 176 to 246 false alarms per hour at the default operating point. "
        "Neither design hypothesis was supported: the time-weighted pre-impact loss lowered UR Fall recall by 0.133 (95% CI 0.067 to 0.211), "
        "and four-phase supervision did not meet the pre-registered false-alarm criterion over four fresh seeds. "
        "Recall ranged from 0.03 to 0.97 when a room or dataset was held out, against 0.64 in-domain. "
        "Joint relevance exceeded a random joint order (deletion gap 0.043, insertion gap 0.072; 90 runs). "
        "We discuss what these results imply for evaluating camera-based pre-impact detection."
    ),
    "keywords": "Fall detection, pre-impact detection, skeleton-based action recognition, graph convolutional networks, explainable AI, dataset shift, pre-registration",
    # Removed for now at the author's request; re-add before submission — IEEE requires a generative-AI
    # disclosure if one applies. Previous text:
    # "Generative-AI disclosure, in line with IEEE policy: an AI assistant (Claude, Anthropic) was used to help draft the text of this article, "
    # "to write and review the analysis, figure and verification scripts in the accompanying repository, and to check reported numbers against the run records. "
    # "The experiments were designed and run by the author, who reviewed all content and is responsible for it."
    "acknowledgment": "",
}

REFS = {
    "tamura": 'T. Tamura, T. Yoshimura, M. Sekine, M. Uchida, and O. Tanaka, “A wearable airbag to prevent fall injuries,” <i>IEEE Trans. Inf. Technol. Biomed.</i>, vol. 13, no. 6, pp. 910–914, Nov. 2009, doi: 10.1109/TITB.2009.2033673.',
    "kfall": 'X. Yu, J. Jang, and S. Xiong, “A large-scale open motion dataset (KFall) and benchmark algorithms for detecting pre-impact fall of the elderly using wearable inertial sensors,” <i>Front. Aging Neurosci.</i>, vol. 13, Art. no. 692865, Jul. 2021, doi: 10.3389/fnagi.2021.692865.',
    "prefallkd": 'T.-H. Chi, K.-C. Liu, C.-Y. Hsieh, Y. Tsao, and C.-T. Chan, “PreFallKD: Pre-impact fall detection via CNN-ViT knowledge distillation,” 2023, arXiv:2303.03634.',
    "jesudhas": 'P. Jesudhas, T. Raghuveera, and S. Jeyaraj, “Computationally efficient non-intrusive pre-impact fall detection system,” 2025, arXiv:2507.03705.',
    "shin": 'J. Shin <i>et al.</i>, “Computer-aided fall recognition using a three-stream spatial-temporal GCN model with adaptive feature aggregation,” 2024, arXiv:2408.12211.',
    "urfd": 'B. Kwolek and M. Kepski, “Human fall detection on embedded platform using depth maps and wireless accelerometer,” <i>Comput. Methods Programs Biomed.</i>, vol. 117, no. 3, pp. 489–501, Dec. 2014, doi: 10.1016/j.cmpb.2014.09.005.',
    "le2i": 'I. Charfi, J. Miteran, J. Dubois, M. Atri, and R. Tourki, “Optimised spatio-temporal descriptors for real-time fall detection: Comparison of support vector machine and Adaboost-based classification,” <i>J. Electron. Imaging</i>, vol. 22, no. 4, Art. no. 041106, 2013, doi: 10.1117/1.JEI.22.4.041106.',
    "upfall": 'L. Martínez-Villaseñor, H. Ponce, J. Brieva, E. Moya-Albor, J. Núñez-Martínez, and C. Peñafort-Asturiano, “UP-Fall detection dataset: A multimodal approach,” <i>Sensors</i>, vol. 19, no. 9, Art. no. 1988, Apr. 2019, doi: 10.3390/s19091988.',
    "stgcn": 'S. Yan, Y. Xiong, and D. Lin, “Spatial temporal graph convolutional networks for skeleton-based action recognition,” in <i>Proc. AAAI Conf. Artif. Intell.</i>, 2018, arXiv:1801.07455.',
    "adam": 'D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2015, arXiv:1412.6980.',
    "sgdr": 'I. Loshchilov and F. Hutter, “SGDR: Stochastic gradient descent with warm restarts,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2017, arXiv:1608.03983.',
    "rise": 'V. Petsiuk, A. Das, and K. Saenko, “RISE: Randomized input sampling for explanation of black-box models,” in <i>Proc. Brit. Mach. Vis. Conf. (BMVC)</i>, 2018, arXiv:1806.07421.',
    "samek": 'W. Samek, A. Binder, G. Montavon, S. Lapuschkin, and K.-R. Müller, “Evaluating the visualization of what a deep neural network has learned,” <i>IEEE Trans. Neural Netw. Learn. Syst.</i>, vol. 28, no. 11, pp. 2660–2673, Nov. 2017.',
    "jain": 'S. Jain and B. C. Wallace, “Attention is not explanation,” in <i>Proc. NAACL-HLT</i>, 2019, pp. 3543–3556, doi: 10.18653/v1/N19-1357.',
    "wiegreffe": 'S. Wiegreffe and Y. Pinter, “Attention is not not explanation,” in <i>Proc. EMNLP-IJCNLP</i>, 2019, pp. 11–20, doi: 10.18653/v1/D19-1002.',
    "adebayo": 'J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, and B. Kim, “Sanity checks for saliency maps,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 31, 2018.',
    "nosek": 'B. A. Nosek, C. R. Ebersole, A. C. DeHaven, and D. T. Mellor, “The preregistration revolution,” <i>Proc. Natl. Acad. Sci. USA</i>, vol. 115, no. 11, pp. 2600–2606, Mar. 2018, doi: 10.1073/pnas.1708274114.',
    "efron": 'B. Efron, “Bootstrap methods: Another look at the jackknife,” <i>Ann. Statist.</i>, vol. 7, no. 1, pp. 1–26, 1979.',
    "torralba": 'A. Torralba and A. A. Efros, “Unbiased look at dataset bias,” in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2011, pp. 1521–1528.',
}

BLOCKS: list = []
add = BLOCKS.append

# ============================================================================================ I. Introduction
add(("sec", "Introduction", "sec:intro"))
add(("p", "A fall that is recognised only after the body reaches the floor can summon help, but it cannot protect the body during the fall. "
          "Devices such as wearable airbags have to act before contact — an early prototype inflated on a trigger issued about 300 ms before impact[@tamura] — so pre-impact detection has been studied mostly with wearable inertial sensors: "
          "the KFall benchmark reports mean lead times of 333 to 403 ms for three detectors[@kfall], and a distilled network on the same data reports 551 ms[@prefallkd]."))
add(("p", "A camera needs nothing worn or charged, but video is often unacceptable in private rooms; a pose skeleton discards the pixels and keeps the motion, an attractive intermediate representation. "
          "Graph-convolutional skeleton models now report over 99% accuracy for fall-versus-non-fall classification on UR Fall and Le2i[@shin], but that is recognition, not anticipation, which has received far less attention from cameras — "
          "the closest study we know classifies short skeleton windows cut at a fixed lead time before impact[@jesudhas]."))
add(("p", "Three features of current evaluation practice limit what such results say about deployment: fixed-lead windows make lead time a property of the input rather than an outcome, "
          "when a deployed system streams and is charged for every warning during normal activity; accuracy and F1 on balanced sets hide the alarm rate per hour of ordinary life, which decides whether a system is tolerable; "
          "and random or unspecified splits put clips from the same rooms and cameras in both training and test sets, hiding sensitivity to dataset shift[@torralba]."))
add(("p", "This paper evaluates a causal ST-GCN on two public datasets under a streaming, pre-registered protocol. We ask four questions."))
add(("enum", [
    "<b>RQ1.</b> Can a lightweight skeleton model warn before impact with useful lead time at high recall, and at what false-alarm rate?",
    "<b>RQ2.</b> Are the joints named at each warning faithful to what drives the model’s score?",
    "<b>RQ3.</b> Does an explicit pre-impact objective, or auxiliary phase supervision, improve anticipation?",
    "<b>RQ4.</b> Do in-domain results survive the removal of a room or a dataset from training?",
]))
add(("p", "The contributions are as follows."))
add(("enum", [
    "A streaming evaluation protocol for fall anticipation in which lead time is measured on warned falls, a warning before the labelled imminent window counts as a false alarm, and operating points are frozen on validation clips.",
    "Pre-registered confirmatory tests, on four fresh seeds, of two design hypotheses that looked promising on a single seed. Neither is supported, and the time-weighted loss lowers recall on UR Fall.",
    "A held-out-domain evaluation (24 runs) in which recall ranges from 0.03 to 0.97 when a room or dataset is withheld.",
    "A deletion/insertion evaluation of the joints named at each warning over 90 runs, analysed with a run-level bootstrap, plus a scripted audit that recomputes every reported number from the saved run folders.",
]))

# ============================================================================================ II. Related work
add(("sec", "Related Work", "sec:related"))
add(("sub", "Post-Fall Detection on UR Fall and Le2i", "sub:post"))
add(("p", "UR Fall has 70 sequences, 30 falls and 40 activities of daily living, from Kinect cameras[@urfd]; Le2i was recorded in home-like environments[@le2i]. "
          "Recent skeleton graph models report very high accuracy on both: Shin <i>et al.</i> report 99.15% on UR Fall and 99.64% on ImViA/Le2i with a three-stream ST-GCN[@shin], "
          "though fall-class sensitivity on UR Fall is only 86.67% in the same paper, unextractable-skeleton frames (853 of 2,995) were discarded, the split is not stated, and the task is classification, not anticipation."))
add(("sub", "Pre-Impact Detection", "sub:pre"))
add(("p", "<b>Wearable sensors.</b> Yu <i>et al.</i> released KFall (32 participants, 21 activities, 15 simulated falls, low-back sensor, times labelled from video) and benchmarked three detectors on a subject-wise split (26/6 subjects)[@kfall]: "
          "a ConvLSTM reached 99.32% sensitivity and a mean lead time of 403 ± 163 ms, against 385 ± 159 ms (SVM) and 333 ± 160 ms (threshold rule), and a distilled model on the same data reports F1 92.66% at 551.3 ms[@prefallkd]."))
add(("p", "<b>Cameras.</b> Jesudhas <i>et al.</i> apply an LSTM to fall-specific 2-D skeleton (MoveNet) features on UP-Fall[@upfall], the first attempt we know of at pre-impact detection from CCTV[@jesudhas]: "
          "15-frame windows at a fixed lead are classified, and with an 80:20 split they report macro-F1 0.88 at 0.5 s lead (pre-impact recall 0.72), from 0.93 at 0.1 s to 0.69 at 0.8 s. Contrasted directly with the present work in Section [#sec:discussion]."))
add(("sub", "Skeleton Networks", "sub:stgcn"))
add(("p", "ST-GCN applies graph convolution over the body graph and temporal convolution over frames[@stgcn], trained here with Adam[@adam] and a cosine schedule[@sgdr]. "
          "Our model is a causal variant (Section [#sec:methods]): temporal convolutions pad left only and every feature uses backward differences, so the network cannot look ahead; offline pose normalisation is the one non-causal step, discussed in Section [#sec:discussion]."))
add(("sub", "Explanation Faithfulness", "sub:faith"))
add(("p", "Deletion and insertion curves were introduced for image classifiers in RISE[@rise], building on region-perturbation measures[@samek]; both ask whether removing an explanation's top-ranked inputs hurts the score more than removing random ones. "
          "Whether attention weights are explanations at all is contested — Jain and Wallace find they often disagree with gradient-based importance[@jain], Wiegreffe and Pinter say the answer depends on the test used[@wiegreffe], and saliency maps can fail sanity checks[@adebayo] — treated here as empirical for one architecture."))
add(("sub", "Reporting Practice", "sub:report"))
add(("p", "Mistaking hypothesis generation for its test lowers a finding's credibility, and hindsight bias makes the mistake hard to avoid[@nosek], a guard rarely applied in this area; "
          "here, the decision rules for the confirmation grid and held-out-domain protocols were committed before the first run each governs (Section [#sec:methods]), with intervals from a paired bootstrap[@efron]."))

# ============================================================================================ III. Methods
add(("sec", "Materials and Methods", "sec:methods"))
add(("sub", "System Overview", "sub:overview"))
add(("p", "[#fig:pipeline] shows the processing chain. A frozen pose estimator converts video into 17-keypoint skeletons, after which pixels are discarded, so only skeletons are stored and modelled. "
          "Skeletons are normalised, enriched with motion features and cut into windows. A spatio-temporal graph network scores every frame with an imminence probability, "
          "a threshold-and-persistence rule turns the score stream into warnings with a lead time, and at each warning the relevance of every joint is extracted and tested by deletion and insertion."))
add(("fig", dict(label="fig:pipeline", file="fig1_pipeline", wide=True,
                 caption="Processing chain: a frozen pose estimator turns video into skeletons (pixels discarded), a causal ST-GCN scores every frame, a threshold-and-persistence rule issues the warning, and joint relevance at the warning frame is scored by deletion and insertion.")))

add(("sub", "Datasets", "sub:data"))
add(("p", "We use UR Fall (70 sequences, camera 0) and the Home and Coffee-room scenes of Le2i (130 clips), pooled into a combined benchmark of 200 clips, 129 falls and 71 normal clips ([#tab:data]); frame counts are converted to seconds, so pooling clips recorded at 24 to 30 fps is safe. "
          "The impact frame <i>t</i><sup>*</sup> comes from each dataset's own annotation (the first frame labelled “lying” on UR Fall, the annotated fall end on Le2i), never from the skeleton the model reads, so lead time is not circular; the UR Fall label falls at or after ground contact, which shortens measured lead time. "
          "A procedurally generated fixture of 320 clips was used only to test the code and is excluded from every result; neither dataset publishes actor identity, so splits are independent by clip, not by subject (Section [#sec:discussion])."))
add(("table", dict(
    label="tab:data", wide=True, spec=r"lccc",
    caption="Datasets after skeleton extraction.",
    header=["Property", "UR Fall", "Le2i (Home, Coffee room)", "Combined"],
    rows=[
        ["Clips (falls / normal)", "70 (30 / 40)", "130 (99 / 31)", "200 (129 / 71)"],
        ["Duration; normal activity", "6.6 min; 5.8 min", "28.6 min; 20.6 min", "35.2 min; 26.4 min"],
        ["Frame rate", "30 fps", "24 to 25 fps", "24 to 30 fps"],
    ])))

add(("sub", "Pose and Features", "sub:pose"))
add(("p", "Skeletons follow the COCO 17-keypoint layout from a frozen, off-the-shelf pose estimator (Ultralytics YOLO11n-pose). "
          "Joints below a confidence of 0.30 (0.35 for the UR Fall ablations) are treated as missing and linearly interpolated, following the two datasets' image resolution rather than an arbitrary choice: "
          "UR Fall is recorded at 640×480 and Le2i at 320×240, so the pose estimator is reliably more confident on UR Fall, where the stricter cutoff discards only genuinely unreliable joints; "
          "the combined benchmark pools both datasets and keeps the lower, 0.30 cutoff throughout, since a threshold tuned to UR Fall would discard usable Le2i joints rather than only bad ones. "
          "The 14 input channels, independent of where the person stands and how far away the camera is, are joint position <m>(x,y)</m> after centring on the mid-hip and scaling by the median torso length; backward-difference velocity <m>(v_x,v_y)</m>, clipped to ±30 torso lengths per second, and acceleration <m>(a_x,a_y)</m>, clipped to ±300; "
          "the bone vector <m>(b_x,b_y)</m>, the offset from each joint to its parent in a fixed spanning tree, and its backward-difference rate; and two channels shared by every joint, the trunk angle from vertical (sign dropped) and its rate, and the mid-hip height and its vertical rate. "
          "The UR Fall ablations use position and velocity <m>(x, y, v_x, v_y)</m> only; the combined-benchmark arms use either the same four channels (arm A) or all 14 (arms B–D). "
          "In the offline evaluation, however, interpolation uses the observed frames on both sides of a gap and the scale is the median torso length over the clip, "
          "whereas a live system can only hold the last value and track a running median."))

add(("sub", "Network Architecture", "sub:model"))
add(("p", "The network maps a window <m>X \\in \\mathbb{R}^{C\\times T\\times V}</m>, over the 17-joint COCO body graph, to one logit per frame. The input channels are batch-normalised and passed through four ST-GCN blocks with 64, 64, 128 and 128 channels. "
          "Each block first applies a spatial graph convolution over the one-hop neighbourhood of every joint, split into <m>K=3</m> partitions: the joint itself, neighbours nearer the body centre (the hips) and neighbours farther from it[@stgcn],"))
add(("eq", "eq:gconv", r"H^{(l+1)} = \sum_{k=1}^{3} \left(A_k \odot M_k\right) H^{(l)} W_k,",
     "<span class=\"m\">H<sup>(l+1)</sup> = &Sigma;<sub>k=1..3</sub> (A<sub>k</sub> &odot; M<sub>k</sub>) H<sup>(l)</sup> W<sub>k</sub></span>"))
add(("p", "where <m>A_k</m> are row-normalised adjacency matrices, <m>M_k</m> is a learnable edge-importance matrix initialised to ones, and <m>W_k</m> is a <m>1\\times 1</m> convolution. "
          "A temporal convolution of kernel size <m>\\kappa = 7</m> then pads only the past, so that the output at frame <m>t</m> reads frames <m>t-6,\\dots,t</m> only,"))
add(("eq", "eq:tconv", r"h'_t = \sum_{j=0}^{\kappa-1} U_j\, h_{t-j},",
     "<span class=\"m\">h&prime;<sub>t</sub> = &Sigma;<sub>j=0..&kappa;&minus;1</sub> U<sub>j</sub> h<sub>t&minus;j</sub></span>"))
add(("p", "followed by batch normalisation, dropout (0.1), a residual connection and a ReLU. With four blocks of kernel 7 and dilation 1 the receptive field is <m>1+\\sum_l(\\kappa-1)d_l = 25</m> frames, equal to the input window on the combined benchmark (30 frames on UR Fall). "
          "A joint-attention module then weights the joints of each frame from that frame’s own features, which keeps the weights causal and attributable to a single frame–joint pair,"))
add(("eq", "eq:attn", r"a_{t,v}=\frac{\exp\!\big(w^{\top}\tanh(U h_{t,v})\big)}{\sum_{u}\exp\!\big(w^{\top}\tanh(U h_{t,u})\big)},\qquad z_t=\sum_{v}a_{t,v}\,h_{t,v}.",
     "<span class=\"m\">a<sub>t,v</sub> = exp(w<sup>T</sup>tanh(U h<sub>t,v</sub>)) / &Sigma;<sub>u</sub> exp(w<sup>T</sup>tanh(U h<sub>t,u</sub>)), &nbsp;z<sub>t</sub> = &Sigma;<sub>v</sub> a<sub>t,v</sub> h<sub>t,v</sub></span>"))
add(("p", "A <m>1\\times 1</m> convolution maps <m>z_t</m> to the imminence logit and <m>p_t</m> is its sigmoid. The attention weights are what we report as the evidence for each warning (we call the module the grounding module). "
          "The model has about 0.4 million parameters. An optional four-way phase head (normal, imminent, falling, grounded) sits beside the imminence head and adds auxiliary supervision. "
          "The ablation variants change one component each: “without grounding” replaces the attention pooling by a mean over joints, “without temporal modelling” sets the temporal kernel to 1 and averages the window into a single score, "
          "and “without velocity” removes the velocity channels."))

add(("sub", "Labels and Objective", "sub:loss"))
add(("p", "With <i>W</i> the length of the imminent window in frames (17 frames, 0.68 s, on the combined benchmark; 20 frames, 0.67 s, on UR Fall), the binary target is"))
add(("eq", "eq:label", r"y_t = \begin{cases} 1, & t^{*}-W \le t \le t^{*},\\ 0, & t < t^{*}-W \ \text{or the clip is normal},\\ \text{ignored}, & t > t^{*}, \end{cases}",
     "<span class=\"m\">y<sub>t</sub> = 1 if t*&minus;W &le; t &le; t*; &nbsp;0 if t &lt; t*&minus;W or the clip is normal; &nbsp;ignored if t &gt; t*</span>"))
add(("p", "The per-frame loss is class-weighted binary cross-entropy with positive weight <m>\\rho = \\min\\{(1-\\pi)/\\pi,\\,20\\}</m>, where <m>\\pi</m> is the positive frame fraction in the training split. "
          "The pre-impact objective scales each frame inside the imminent window by an exponential in the time to impact <m>d_t = (t^{*}-t)/f_s</m>,"))
add(("eq", "eq:weight", r"w_t = \frac{e^{\lambda d_t}}{Z},\qquad Z=\frac{e^{\lambda D}-1}{\lambda D},\qquad 0\le d_t\le D=\frac{W}{f_s},",
     "<span class=\"m\">w<sub>t</sub> = e<sup>&lambda;d<sub>t</sub></sup> / Z, &nbsp;Z = (e<sup>&lambda;D</sup>&minus;1) / (&lambda;D), &nbsp;0 &le; d<sub>t</sub> &le; D = W / f<sub>s</sub></span>"))
add(("p", "and <m>w_t = 1</m> elsewhere. <m>Z</m> normalises the mean weight over the window to one, so <m>\\lambda</m> can change without changing the effective learning rate, and <m>\\lambda = 0</m> recovers the plain loss. "
          "With <m>m_t</m> the mask of non-ignored frames and <m>\\ell_t</m> the weighted cross-entropy of frame <m>t</m>,"))
add(("eq", "eq:loss", r"\mathcal{L} = \frac{\sum_t m_t w_t \ell_t}{\sum_t m_t w_t} + 0.5\,\mathcal{L}_{\mathrm{phase}} + 0.1\,\mathcal{L}_{\mathrm{cons}},",
     "<span class=\"m\"><span class=\"cal\">L</span> = &Sigma;<sub>t</sub> m<sub>t</sub>w<sub>t</sub>&ell;<sub>t</sub> / &Sigma;<sub>t</sub> m<sub>t</sub>w<sub>t</sub> + 0.5 <span class=\"cal\">L</span><sub>phase</sub> + 0.1 <span class=\"cal\">L</span><sub>cons</sub></span>"))
add(("p", "where the last two terms exist only for the phase arms. The four phases are normal, imminent (the <i>W</i> frames before the annotated fall onset), falling (onset to impact) and grounded (after impact); "
          "<m>\\mathcal{L}_{\\mathrm{phase}}</m> is a cross-entropy over them with capped inverse-frequency class weights, "
          "and <m>\\mathcal{L}_{\\mathrm{cons}}</m> is the mean squared difference between <m>p_t</m> and the phase head’s probability mass on the imminent and falling phases. "
          "The full UR Fall model uses <m>\\lambda = 1.5</m>; all combined-benchmark arms use <m>\\lambda = 0</m> because the UR Fall result below showed no benefit from the weighting."))

add(("sub", "Decision Rule and Operating-Point Selection", "sub:decision"))
add(("p", "[#alg:stream] turns the score stream into warnings. A warning fires at the <i>k</i>-th consecutive frame at which the score reaches a threshold <m>\\tau</m>, "
          "and a refractory period of <m>R</m> frames (25 on the combined benchmark, 30 on UR Fall) suppresses repeat alarms from one episode. "
          "The warning time <m>t_{\\mathrm{warn}}</m> is the <i>k</i>-th frame, because the system cannot know a run of <i>k</i> frames occurred earlier. Lead time is"))
add(("algo", dict(
    label="alg:stream", caption="Streaming warning generation (one clip).",
    lines=[
        ("req", "scores <m>p_1, p_2, \\dots</m> arriving one frame at a time; threshold <m>\\tau</m>; persistence <m>k</m>; refractory period <m>R</m>"),
        ("state", "<m>\\text{run} \\leftarrow 0</m>; <m>\\text{cooldown} \\leftarrow 0</m>"),
        ("for", "each new frame <m>t</m>"),
        ("if", "<m>p_t \\ge \\tau</m>"),
        ("state", "<m>\\text{run} \\leftarrow \\text{run}+1</m>"),
        ("else", ""),
        ("state", "<m>\\text{run} \\leftarrow 0</m>"),
        ("endif", ""),
        ("if", "<m>\\text{cooldown} > 0</m>"),
        ("state", "<m>\\text{cooldown} \\leftarrow \\text{cooldown}-1</m> // suppressed"),
        ("elsif", "<m>\\text{run} \\ge k</m>"),
        ("state", "emit a warning with <m>t_{\\mathrm{warn}} \\leftarrow t</m>"),
        ("state", "<m>\\text{cooldown} \\leftarrow R</m>"),
        ("endif", ""),
        ("endfor", ""),
    ])))
add(("eq", "eq:lead", r"L = (t^{*} - t_{\mathrm{warn}})/f_s,",
     "<span class=\"m\">L = (t* &minus; t<sub>warn</sub>) / f<sub>s</sub></span>"))
add(("p", "reported over correctly warned falls only: a warning inside the window <m>[t^{*}-W,\\,t^{*}]</m> counts as a hit (the earliest one sets the lead time), a fall with no such warning is a miss, and any warning in a normal clip, or before the imminent window in a fall clip, is a false alarm, since that frame is labelled normal; warnings after impact are neither credited nor penalised. "
          "Recall is pooled (warned falls divided by tested falls, summed over folds), and false alarms are counted and also expressed per hour of normal activity."))
add(("p", "The pair <m>(\\tau, k)</m> is chosen on validation clips only and frozen into the checkpoint, so the test set never influences it: every combination on a grid of <m>\\tau \\in \\{0.05, 0.10, \\dots, 0.95\\}</m> and <m>k \\in \\{1,2,3,5,8\\}</m> is scored by running [#alg:stream] on every validation clip, and among the combinations whose false-alarm rate stays within the budget (2 per hour) and that warn at least one fall, the one with the longest mean lead time is kept, ties broken by recall; if none qualifies, a default <m>(0.70, 3)</m> is used and the validation score records a failing AUC of <m>-1</m>. "
          "The same validation score selects the training epoch: the mean lead time at the selected operating point, or the frame-level AUC minus one when no point meets the budget."))

add(("sub", "Evaluation Protocols", "sub:protocol"))
add(("p", "In-domain evaluation uses five-fold cross-validation over clips, with folds fixed by a split seed so that every arm and every training seed scores the same clips and contrasts are paired. "
          "Held-out-domain evaluation uses four protocols that remove a place or dataset from training: UR Fall to Le2i, Le2i to UR Fall, leave the Coffee room out, and leave the Home scene out. "
          "Validation clips come from the training side only, and the test domain influences no choice; both kinds of run share training, operating-point selection and the streaming test. "
          "Full hyperparameters (window and stride, optimiser, schedule, batch size, phase and consistency weights, augmentation) are in the released configuration files, one per arm and protocol."))

add(("sub", "Faithfulness Test", "sub:ftest"))
add(("p", "At each warning the joints are ranked by relevance (the attention weights of the warning frame; gradient × input for one ablation), then removed in that order: a removed joint has all its channels set to zero in every frame of the window, and the score is read at the warning frame, giving <m>V+1=18</m> points per curve; "
          "insertion starts from a blank skeleton and adds the joints in the same order, and each curve is compared with the mean of five random orders, since removing joints produces skeletons the model never saw in training, so part of any score drop is distribution shift that the random-order control suffers equally and that is subtracted out. "
          "With <m>A(\\cdot)</m> the trapezoidal area under a curve, normalised by the number of steps, the gaps are"))
add(("eq", "eq:gaps", r"\Delta_{\mathrm{del}} = A_{\mathrm{rand}}^{\mathrm{del}} - A_{\mathrm{rel}}^{\mathrm{del}},\qquad \Delta_{\mathrm{ins}} = A_{\mathrm{rel}}^{\mathrm{ins}} - A_{\mathrm{rand}}^{\mathrm{ins}},",
     "<span class=\"m\">&Delta;<sub>del</sub> = A<sup>del</sup><sub>rand</sub> &minus; A<sup>del</sup><sub>rel</sub>, &nbsp;&Delta;<sub>ins</sub> = A<sup>ins</sup><sub>rel</sub> &minus; A<sup>ins</sup><sub>rand</sub></span>"))
add(("p", "so positive values mean the named joints matter more than random ones. The run, not the explanation, is the unit of analysis, because explanations from one model are not independent."))

add(("sub", "Statistical Analysis and Pre-Registration", "sub:stats"))
add(("p", "Intervals come from a paired clip-level bootstrap[@efron] (2,000 resamples). Clips are resampled once and the same indices are used for every seed and arm, because seeds re-score the same clips and are not extra data. "
          "A treatment “reduces false alarms” only if (1) the 95% interval of the seed-averaged paired difference lies entirely below zero, "
          "(2) the treatment has fewer false alarms in at least three of four seeds, and (3) its false-alarm rate is lower at matched recall (0.60 and 0.65, read from the pooled out-of-fold operating curve). "
          "“Improves recall” uses the same test without (3). Failure of a rule is reported as “not shown”, which is not a finding of no effect. Seed 0 generated the hypotheses and is descriptive only. "
          "No multiplicity correction is applied. Faithfulness intervals use a run-level bootstrap (10,000 resamples) with runs weighted by the number of explanations they scored. "
          "The three conditions test different things and can disagree: condition (1) asks whether the seed-averaged paired difference is reliably away from zero under resampling of clips, which is a property of the mean across seeds; "
          "condition (2) asks whether that mean is not an artefact of one atypical seed, by requiring the same direction in most seeds taken one at a time; "
          "condition (3) asks whether the advantage survives a different choice of operating point. "
          "A confidence interval on the seed-averaged difference alone speaks only to condition (1); a contrast that clears (1) but fails (2) is one where the average is pulled negative by a small number of seeds while the rest show little or no advantage, which is exactly the pattern reported for arm C below."))
add(("p", "The decision rules for the confirmation grid and the held-out-domain protocols were written before the runs and extended only by dated addenda (version-control timestamps: 11 s and four days before the respective first runs). "
          "The first execution of the held-out-domain runs was invalid, because every run had tested on ordinary fold 0; this was caught because recall was identical across protocols with different test sets, none of those numbers is used, a verifier now checks that each run tested only on its held-out domain, and the experiment was rerun. "
          "The UR Fall seed 0–2 grid predates the confirmation plan, so the interval reported for its headline contrast (Section [#sec:results]) is exploratory."))
add(("sub", "Reproducibility and Availability", "sub:repro"))
add(("p", "Every run saves its resolved configuration, environment record, split, history, checkpoint and per-clip outcomes, and a verification script (<code>scripts/verify_results.py</code>) recomputes the reported figures from the per-run totals, a different source from the per-clip analysis that produced them, and checks all planned runs exist; all 27 checks pass. "
          "Code, configurations and the pre-registration files are available at <code>github.com/adityaayushman/FBimpact</code>; the datasets are public and must be obtained from their authors, and the derived skeleton caches are not redistributed."))

# ============================================================================================ IV. Results
add(("sec", "Results", "sec:results"))
add(("fig", dict(label="fig:results", file="fig_results_grid", wide=True, width_frac=0.7,
                 caption="Headline results (panels as labelled; 95% bootstrap intervals where shown).")))
add(("sub", "Ablations on UR Fall", "sub:urfall"))
add(("p", "[#fig:results]a summarises the six-variant ablation on UR Fall (30 falls, five folds; per-seed values plotted there): removing the pre-impact time-weighted loss raised pooled recall from 0.633 to 0.767 (paired bootstrap difference +0.133, 95% CI +0.067 to +0.211) and left lead time unchanged (0.491 s against 0.489 s), consistently across all three seeds. "
          "Removing the grounding (attention) module instead left recall at the same 0.767 with a longer lead time (0.531 s, one seed only), and the plain baseline (no attention, no pre-impact loss) exceeded the full model by +0.078 (95% CI −0.022 to +0.189), recall 0.711, higher in two of three seeds. "
          "Removing temporal modelling reduced recall to 0.333 and lead time to 0.336 s, and removing velocity features reduced recall to 0.533, so anticipation relies on motion over the window; these last two variants have a single seed each and are read as large effects rather than precise values. "
          "The baseline alone ranged from 0.600 to 0.833 across seeds, comparable to most between-variant gaps, and a single-seed run of the grid had first placed the baseline ahead of every variant. "
          "UR Fall holds only 5.8 minutes of normal activity, so one alarm moves a single fold’s false-alarm rate by about 52 per hour and false-alarm rates are not interpreted on this dataset."))
add(("sub", "Pre-Registered Confirmation on the Combined Benchmark", "sub:confirm"))
add(("p", "The hypothesis that the 14-channel features and four-phase supervision reduce false alarms came from one seed, on which the false-alarm count fell from 135 to 100 to 67 as arms A, B and C were introduced. "
          "It was therefore tested on four fresh seeds (80 runs: four arms, seeds 1 to 4, five folds). "
          "The arms differ in one component each: A uses the four channels <m>(x, y, v_x, v_y)</m>, B the 14-channel features, C adds the four-phase head with the consistency term to B, and D keeps the phase head but drops the consistency term. "
          "[#tab:arms] gives the arm means and [#tab:contrasts] the paired contrasts."))
add(("table", dict(
    label="tab:arms", wide=False, spec=r"p{0.34\columnwidth}cccc",
    caption="Combined benchmark, seeds 1–4 (mean ± sd over seeds; 129 falls, 26.4 min of normal activity). “Per h” is the mean count divided by 0.44 h.",
    header=["Arm", "Recall", "False alarms", "Per h", "Lead (s)"],
    rows=[
        ["A: four channels", "0.632±0.057", "108.3±18.2", "246", "0.426"],
        ["B: 14 channels", "0.653±0.053", "100.8±25.2", "229", "0.433"],
        ["C: B + phase head, consistency", "0.643±0.019", "83.5±4.7", "190", "0.435"],
        ["D: phase head, no consistency", "0.680±0.033", "77.3±11.6", "176", "0.410"],
    ])))
add(("table", dict(
    label="tab:contrasts", wide=True, spec=r"p{0.28\textwidth}cccc",
    caption="Paired contrasts under the pre-registered rule. Negative Δ false alarms favour the first-named arm.",
    header=["Contrast", "Δ false alarms (95% CI)", "Seeds with fewer", "Δ recall (95% CI)", "Verdict"],
    rows=[
        ["B − A: features", "−7.5 (−18.5, +4.3)", "2/4", "+0.021 (−0.019, +0.064)", "Not shown"],
        ["C − B: phase supervision", "−17.3 (−28.8, −6.8)", "2/4", "−0.010 (−0.056, +0.037)", "Not shown"],
        ["D − B: head and loss only", "−23.5 (−34.5, −13.5)", "2/4", "+0.027 (−0.023, +0.076)", "Not shown"],
        ["C − D: consistency coupling", "+6.3 (+2.0, +10.5)", "1/4", "−0.037 (−0.066, −0.008)", "Not shown"],
    ])))
add(("p", "Four-phase supervision (C) lowered the seed-averaged false-alarm count from 100.8 to 83.5 without a recall cost, and its interval lay below zero, satisfying the first condition. "
          "However, C produced fewer false alarms than B in only two of four seeds, where the rule requires three. "
          "The aggregate reduction is driven largely by one unfavourable baseline seed (133 false alarms in seed 2); in the other seeds the two arms are close or B is ahead. "
          "The same pattern holds for D against B, the features contrast has an interval that includes zero, and the consistency term increased false alarms (+6.3) and lowered recall (−0.037) with intervals that exclude zero, "
          "an exploratory observation that this term may be harmful ([#fig:results]b). Under the pre-registered rule every contrast is “not shown”, and the earlier drop from 135 to 67 was largely seed variation. "
          "The aggregate improvement and the “not shown” verdict are not in tension: the seed-averaged interval shows the mean effect is reliably negative (condition (1)), but it fails condition (2), which exists precisely to catch a mean that one unfavourable seed can produce on its own. "
          "The correct reading of C − B is therefore “not confirmed under the pre-registered rule”, not “no effect” and not “confirmed”; the 17.3-false-alarm average reduction is real in these runs but was not shown to replicate seed to seed, which is the standard the pre-registration set for acting on it."))
add(("sub", "Operating Points at Matched Recall", "sub:matched"))
add(("p", "Moving along the operating curve reduces false alarms substantially ([#fig:results]c): at recall 0.60 the four arms sit at about 35 to 77 false alarms per hour (seed ranges), against 176 to 246 per hour at the default operating point, with arms B–D descriptively below A (49 to 57 against 71 per hour) though this was not confirmed by the pre-registered test. "
          "This is only a secondary, exploratory robustness check, since a threshold chosen on test scores is what the validation-frozen operating point exists to avoid, and even the best operating points correspond to tens of false alarms per hour of normal activity."))
add(("sub", "Held-Out Domains", "sub:heldout"))
add(("p", "[#tab:heldout] shows recall when a room or dataset was never seen in training ([#fig:results]d), which depended strongly on the domain and moved in both directions. "
          "It fell by 0.23 to 0.39 for UR Fall to Le2i and for leaving the Coffee room out, and rose by 0.22 to 0.29 for Le2i to UR Fall and for leaving the Home scene out, relative to 0.64 in-domain; "
          "the highest recall (Le2i to UR Fall) came with the highest false-alarm rates (650 and 664 per hour). "
          "Seed-averaged frame-level AUC stayed between 0.75 and 0.99 in every cell, so the score kept most of its ranking ability while recall at the frozen threshold varied widely; whether this reflects threshold miscalibration under domain shift was not tested. "
          "The four-phase arm showed no consistent difference from the control: higher recall in two protocols, lower in two, and one seed collapsed to recall 0.03 on UR Fall to Le2i, where training used only 22 falls. These runs describe generalisation only and carry no information about the four-phase hypothesis."))
add(("table", dict(
    label="tab:heldout", wide=True, spec=r"lcp{0.235\textwidth}p{0.235\textwidth}",
    caption="Held-out-domain results (three seeds per cell; control / four-phase). Each cell gives recall [range], then raw anticipated–missed [range] and raw false alarms [range]; FA/h is the mean rate. Anticipated + missed = test falls.",
    header=["Protocol", "Test falls", "Control (recall; anticipated–missed; FA, FA/h)", "Four-phase (recall; anticipated–missed; FA, FA/h)"],
    rows=[
        ["UR Fall → Le2i", "99", "0.411 [0.374,0.455]; 37–45–54–62; 19–82 FA, 148/h", "0.253 [0.030,0.364]; 3–36–63–96; 10–40 FA, 71/h"],
        ["Le2i → UR Fall", "30", "0.933 [0.867,0.967]; 26–29–1–4; 54–81 FA, 650/h", "0.911 [0.867,0.967]; 26–29–1–4; 48–90 FA, 664/h"],
        ["Leave Coffee room out", "62", "0.349 [0.339,0.355]; 21–22–40–41; 20–22 FA, 97/h", "0.398 [0.290,0.500]; 18–31–31–44; 23–58 FA, 196/h"],
        ["Leave Home out", "37", "0.865 [0.838,0.892]; 31–33–4–6; 11–23 FA, 142/h", "0.892 [0.865,0.919]; 32–34–3–5; 7–19 FA, 100/h"],
    ])))
add(("p", "The raw counts behind those recall ranges confirm the pattern is real, not an artefact of pooling: the held-out test sets differ sharply in size (99 falls for UR Fall to Le2i against 30 for Le2i to UR Fall), "
          "and on UR Fall to Le2i the four-phase arm anticipated as few as 3 of 99 falls in one seed against 36 in the other two, while the control arm anticipated 37 to 45; the single low seed drives most of the recall range reported for this protocol. "
          "Because the held-out test sets hold only 4.0 to 8.6 minutes of normal activity (Section [#sec:discussion]), the raw false-alarm counts, not the derived per-hour rate, are the quantity to compare across seeds; a difference of one or two alarms moves the rate by 7 to 15 per hour without indicating a real change in behaviour."))
add(("sub", "Explanation Faithfulness", "sub:faithres"))
add(("p", "Across 90 real-data runs (677 explanations) both gaps were reliably positive: deletion +0.043 (95% CI +0.012 to +0.074) and insertion +0.072 (+0.043 to +0.098), positive in 69% and 66% of runs. "
          "The effect is small and not uniform by subgroup ([#fig:results]e,f, with per-subgroup intervals): it is largest for the combined-benchmark models and weak on UR Fall, and the point estimates for the Le2i baseline are negative with intervals that include zero, against positive gaps for the Le2i full model. "
          "The pooled figures exclude 18 runs on the procedurally generated fixture; an earlier version of the pooling included them (+0.041, +0.069), a flaw that was found and corrected without changing the conclusion. "
          "These results neither confirm nor refute the general claim that attention weights are unreliable explanations[@jain]; "
          "they show that, for this architecture, joint attention carries a small but reliable amount of information about which joints the score depends on. The pooling was decided after the runs and is exploratory."))
add(("sub", "Computational Cost and Verification", "sub:cost"))
add(("p", "On an RTX 4050 laptop GPU the base model runs at 16.3 ms per frame (61 fps) on GPU and 35.0 ms per frame (28.6 fps) on CPU at batch size 1, for the ST-GCN scoring stage only; "
          "pose estimation was not timed in this pipeline, since skeletons were extracted once and cached, so no end-to-end, frame-in-to-warning-out latency is reported. "
          "Because the pose estimator is the larger of the two models and would run on every frame in deployment, these figures should not be read as or compared against an end-to-end processing time; "
          "a deployment estimate needs the pose estimator measured on the same hardware in the same streaming loop, left to future work."))

# ============================================================================================ V. Discussion
add(("sec", "Discussion", "sec:discussion"))
add(("sub", "Principal Findings", "sub:principal"))
add(("p", "On RQ1, a causal skeleton model gives 0.41 to 0.49 s of mean lead time at 63 to 68% recall under clip-independent cross-validation, of the same order as wearable pre-impact detectors[@kfall][@prefallkd] and the camera study's lead[@jesudhas], "
          "but the false-alarm rate is the dominant barrier: 176 to 246 per hour at the default operating point, one every 15 to 20 seconds of normal activity, still tens per hour at the best operating points; "
          "neither figure is a deployment-ready result, reported here as the system's current limits rather than a qualified success. "
          "On RQ2, the named joints beat a random order by a small, reliable margin. On RQ3, the time-weighted pre-impact loss lowered recall on UR Fall in all three seeds and bought no lead time, "
          "and four-phase supervision did not meet the pre-registered criterion. On RQ4, in-domain recall is an unreliable guide to a new setting, in either direction."))
add(("sub", "Comparison with Prior Work", "sub:compare"))
add(("p", "The comparison with published evidence is qualitative, since the studies differ in task, data and split. Skeleton ST-GCN models reach about 99% accuracy on UR Fall and Le2i[@shin], but that is fall-versus-non-fall accuracy (86.67% fall-class sensitivity in the same paper), not anticipation under an alarm-rate criterion, where the present pooled recall is 0.63–0.77 (UR Fall) and 0.63–0.68 (combined) at 176–246 false alarms per hour: task and metric, not architecture, determine apparent performance. "
          "Pre-impact lead times of about 0.33–0.55 s for wearables[@kfall][@prefallkd] and 0.5 s in the camera study[@jesudhas] are similar in magnitude to the realised 0.41–0.49 s here, though lead is an outcome of a streaming detector in this work and a fixed input-window property in [@jesudhas]. "
          "A fall-class recall of 0.72 at 0.5 s lead with an 80:20 split[@jesudhas] is comparable in size to the present 0.63–0.68, but not in construction: the present protocol also charges false alarms per hour, and unlike the splits used there and in[@shin] (neither states how clips were assigned to train or test), held-out-domain testing here shows recall of 0.03–0.97 against 0.64 in-domain."))
add(("p", "Attention relevance exceeding a random order by +0.043 (deletion) and +0.072 (insertion) is a small, reliable effect, consistent with the view that whether attention is a faithful explanation[@jain] depends on the test used[@wiegreffe]. "
          "Neither design hypothesis was supported: the pre-impact loss lowered UR Fall recall and phase supervision was not shown to reduce false alarms, reported with the same prominence as the positive results."))
add(("sub", "Implications for Evaluation Practice", "sub:practice"))
add(("p", "Four practices follow: report the alarm rate per hour and charge warnings before the imminent window; treat lead time as an outcome on warned falls with the operating point frozen on validation data; "
          "include a held-out-domain test, since in-domain recall can overstate or understate performance elsewhere; and use several seeds with paired, pre-specified comparisons before accepting a design change — two apparent improvements here (135 to 67 false alarms; the baseline's superiority) were largely seed variation, overturned by multi-seed testing."))
add(("sub", "Limitations and Threats to Validity", "sub:limits"))
add(("p", "<i>Construct validity.</i> Both datasets contain acted falls by young volunteers, not recorded falls of older adults, and the impact frame is an annotation proxy. "
          "<i>Independence.</i> Splits are independent by clip, not by subject; a held-out scene removes the room and camera but not necessarily the people, which is a potential subject-level data-leakage risk and not only a stylistic caveat. "
          "The held-out-domain protocol bounds its effect somewhat, because a new room or dataset also tends to bring different volunteers, but neither public dataset publishes actor identity, so this cannot be checked, and an in-domain fold may share a person's gait or build between its training and test clips. "
          "<i>Sample size and evidence strength.</i> UR Fall has 30 falls and 5.8 minutes of normal activity (per-fold recall 0.12 to 1.00); held-out test sets hold 4.0 to 8.6 minutes, so one false alarm moves the rate by 7 to 15 per hour; "
          "three UR Fall ablation variants have a single seed, the confirmation uses four seeds, and the four contrasts and two metrics were analysed without multiplicity correction. "
          "<i>Offline preprocessing.</i> Interpolation across dropped joints and scaling by the clip’s median torso length use frames after the current one, which a streaming system cannot; a live implementation can only hold the last valid joint position and track a running median through a missing-pose interval. "
          "On a synthetic fixture the mean drift between offline and streaming normalisation was small (0.001 in position, 0.032 in velocity), but individual frames around a dropout differed sharply (worst case 11.98 in normalised units); "
          "the effect on the real data was not quantified, so offline results should be read as mild upper bounds on live behaviour. "
          "The practical concern is not that this adds noise evenly: pose confidence tends to fall exactly as a person is falling or has landed, which is when missing-pose intervals are most likely and when the decision of whether to warn is made. "
          "A held-last-value feature freezes velocity and acceleration through the gap rather than tracking the fall, which would most plausibly delay the score’s rise and shorten the realised lead time, or in the worst case suppress a warning, rather than only adding symmetric noise; "
          "this directional risk, not only its average size, should be checked on real clips before the reported lead times are used to size a deployment. "
          "<i>Measurement and scope.</i> One frozen pose estimator was used, with skeletons usable in 80 to 85% of frames; the pre-impact loss was tested on UR Fall only, explanation methods other than attention were not compared, and the faithfulness pooling was decided after the runs."))

# ============================================================================================ VI. Conclusion
add(("sec", "Conclusion", "sec:conclusion"))
add(("p", "A causal skeleton model can warn roughly 0.4 to 0.5 s before impact and detect about two thirds of acted falls, but at a false-alarm rate far too high for deployment, with recall varying from 0.03 to 0.97 across held-out rooms and datasets. "
          "Neither design idea intended to improve anticipation, a time-weighted pre-impact loss and four-phase supervision, was supported by pre-registered tests, though the joints named by attention carry a small, reliable signal about what drives the score. "
          "The methodological result matters as much as the model: pre-registered decision rules, multi-seed paired testing and held-out-domain evaluation changed three early conclusions, and the final figures are recomputed from saved runs by an automated check; "
          "we recommend camera-based pre-impact detection be reported with an alarm-rate metric and a held-out-domain test. Direct extensions: repeat the pre-impact-loss test on the combined benchmark, compare other relevance methods with attention, and evaluate on data with actor labels for subject-independent splits."))

CSS = """
@page { size: letter; margin: 0.75in 0.625in 0.95in 0.625in; @bottom-center { content: counter(page); font: 8pt "Times New Roman", serif; } }
* { box-sizing: border-box; }
body { font: 10pt/1.2 "Times New Roman", Times, serif; color: #000; margin: 0; }
header { text-align: center; margin-bottom: 14pt; }
h1 { font: 24pt/1.12 "Times New Roman", serif; font-weight: normal; margin: 0 0 12pt; }
.a { font-size: 11pt; margin-bottom: 4pt; }
.au { display: flex; justify-content: center; gap: 0.5in; margin-bottom: 10pt; }
.au-block { font-size: 11pt; line-height: 1.3; }
.an { margin-bottom: 2pt; }
.aa { font-size: 10pt; }
.aff { font-size: 9pt; font-style: italic; }
main { column-count: 2; column-gap: 0.25in; text-align: justify; hyphens: auto; }
.abs { font-size: 9pt; font-weight: bold; margin: 0 0 6pt; }
p { margin: 0 0 0; text-indent: 0.2in; }
p + p, .eq + p { text-indent: 0.2in; }
h2 { font: 10pt "Times New Roman", serif; font-weight: normal; text-transform: uppercase; text-align: center; margin: 11pt 0 5pt; break-after: avoid; letter-spacing: 0.02em; }
h3 { font: italic 10pt "Times New Roman", serif; margin: 7pt 0 3pt; break-after: avoid; text-align: left; }
ol { margin: 3pt 0 3pt 0; padding-left: 0.28in; }
li { margin: 0 0 2pt; }
.eq { display: flex; align-items: baseline; justify-content: space-between; margin: 5pt 0; text-align: left; font-size: 9.5pt; }
.eqbody { flex: 1; text-align: center; }
.eqn { flex: 0 0 auto; padding-left: 6pt; }
.m { font-style: italic; } .m .rm { font-style: normal; } .m sub, .m sup { font-size: 70%; }
.m .cal { font-family: "Times New Roman", serif; font-style: italic; }
figure { margin: 6pt 0; break-inside: avoid; }
figure img { width: 100%; display: block; }
figcaption { font-size: 8pt; text-align: justify; margin-top: 3pt; }
.fig.wide, .tbl.wide, .alg { column-span: all; }
.fig.wide img { width: 100%; }
.tbl { margin: 6pt 0; break-inside: avoid; }
.tcap { font-size: 8pt; text-align: center; letter-spacing: 0.03em; }
.tttl { font-size: 8pt; text-align: center; text-transform: none; margin-bottom: 3pt; }
table { width: 100%; border-collapse: collapse; font-size: 8pt; line-height: 1.15; text-align: left; hyphens: manual; }
thead th { border-top: 0.8pt solid #000; border-bottom: 0.5pt solid #000; padding: 2pt 3pt; font-weight: bold; vertical-align: bottom; }
tbody td { padding: 1.6pt 3pt; vertical-align: top; }
tbody tr:last-child td { border-bottom: 0.8pt solid #000; }
.alg { margin: 6pt 0; break-inside: avoid; border-top: 0.8pt solid #000; border-bottom: 0.8pt solid #000; font-size: 8pt; line-height: 1.28; text-align: left; hyphens: manual; }
.algt { padding: 2pt 0; border-bottom: 0.5pt solid #000; margin-bottom: 2pt; }
.al { display: flex; padding: 0.3pt 0; }
.ln { flex: 0 0 12pt; text-align: right; padding-right: 5pt; color: #333; }
.at { flex: 1; }
.cm { color: #555; font-style: italic; margin-left: 4pt; }
.refh { margin-top: 12pt; }
.refs { padding-left: 0; list-style: none; font-size: 8pt; text-align: left; line-height: 1.15; }
.refs li { margin: 0 0 2.5pt; padding-left: 0.3in; text-indent: -0.3in; }
.rn { display: inline-block; width: 0.3in; text-indent: 0; }
a { color: inherit; text-decoration: none; }
code { font-family: "Courier New", monospace; font-size: 0.85em; }
"""


def main() -> int:
    for b in BLOCKS:
        if b[0] in ("sec", "sub") and not (len(b) > 2 and b[2]):
            raise SystemExit(f"every section needs a label: {b[1]}")
    doc = Doc(META, BLOCKS, REFS)
    (HERE / "fbimpact_ieee.tex").write_text(doc.tex(), encoding="utf-8")
    (HERE / "fbimpact_ieee.html").write_text(doc.html(CSS), encoding="utf-8")
    words = sum(len(b[1].split()) for b in BLOCKS if b[0] == "p")
    print(f"wrote paper/fbimpact_ieee.tex and .html | references: {len(doc.cite_order)} | prose words: {words}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
