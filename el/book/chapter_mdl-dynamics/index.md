<!--en:25a68c1e-->
# Δυναμική: διαφορικές εξισώσεις και παραγωγικές ροές

<!--en:5b5ca6dc-->
Ένα υπολειμματικό δίκτυο προσθέτει μια μικρή ενημέρωση στην είσοδό του σε κάθε επίπεδο, η κατάβαση κλίσης μετακινεί τα βάρη καθοδικά βήμα προς βήμα και ένα μοντέλο διάχυσης μετατρέπει τον θόρυβο σε εικόνα κατά μήκος ενός εκπαιδευμένου διανυσματικού πεδίου. Και τα τρία διακριτοποιούν διαφορικές εξισώσεις, δηλαδή κανόνες που καθορίζουν πόσο γρήγορα μεταβάλλεται μια κατάσταση. Δύο πρακτικά ερωτήματα προκύπτουν αμέσως: πόσο λίγα βήματα μπορεί να κάνει ένας δειγματολήπτης και πώς μπορούμε να μάθουμε την κατεύθυνση της ταχύτητας ή του score αποκλειστικά από εικόνες παραδειγμάτων;

<!--en:557aa4ba-->
Η σταδιακή προσθήκη θορύβου στις εικόνες εκπαίδευσης απαντά στο δεύτερο ερώτημα από την αντίστροφη πλευρά. Παρότι κάθε θορυβώδες σωματίδιο περιπλανιέται απρόβλεπτα, η πυκνότητα ολόκληρου του νέφους εξελίσσεται ντετερμινιστικά και η αντιστροφή αυτής της εξέλιξης μετατρέπει τον γκαουσιανό θόρυβο ξανά σε δεδομένα. Τα προηγούμενα κεφάλαια σταματούν πριν από αυτό το μαθηματικό υπόβαθρο: η οπισθοδιάδοση παραγωγίζει έναν σταθερό υπολογιστικό γράφο αντί για τη λύση μιας συνήθους διαφορικής εξίσωσης (ordinary differential equation, ODE), η στατική θεωρία πιθανοτήτων δεν παρακολουθεί κινούμενες πυκνότητες και οι αυξήσεις κίνησης Brown τάξης $\sqrt{\Delta t}$ ανατρέπουν τον συνήθη κανόνα της αλυσίδας.

<!--en:67dc6f1b-->
Το κεφάλαιο αναπτύσσεται σε τρία στάδια. Πρώτον, οι ντετερμινιστικές ODE μετακινούν μεμονωμένες καταστάσεις αναλυτικά και αριθμητικά: ο ταχύτερα αποσβενόμενος ρυθμός περιορίζει άνω το μέγεθος βήματος της κατάβασης κλίσης και κάθε ρητού επιλυτή Runge–Kutta (:numref:`sec_mdl-euler-runge-kutta`), ενώ οι πιο ευθείες τροχιές μεταφοράς επιτρέπουν παραγωγή σε λίγα βήματα (:numref:`sec_mdl-rectified-flow`). Στην πορεία, οι οδηγούμενες γραμμικές ODE δίνουν την αναδρομική σχέση των μοντέλων χώρου καταστάσεων (:numref:`subsec_mdl-ode-driven-linear`, :numref:`sec_ssm`), ενώ τα βαθιά υπολειμματικά δίκτυα (:numref:`sec_resnet`) οδηγούν στις Neural ODE και στις συνεχείς κανονικοποιητικές ροές (:numref:`sec_mdl-neural-odes-cnf`). Δεύτερον, ο στοχαστικός λογισμός αποκαθιστά τον κανόνα της αλυσίδας (:numref:`sec_mdl-sdes`) και παρακολουθεί τις πυκνότητες νεφών μέσω της εξίσωσης Fokker–Planck, δείχνοντας ότι η αντιστροφή του χρόνου απαιτεί μόνο τη *συνάρτηση score* $\nabla \log p_t$ (:numref:`sec_mdl-fokker-planck-probability-flow`). Τρίτον, η παλινδρόμηση ελαχίστων τετραγώνων πάνω σε θορυβώδη ή παρεμβαλλόμενα ζεύγη μαθαίνει απευθείας το score ή την περιθώρια ταχύτητα χωρίς ετικέτες ground truth για το πεδίο (:numref:`sec_mdl-score-matching-diffusion-flow`, :numref:`sec_mdl-flow-matching-transport`).

<!--en:518ab661-->
Οι αναγνώστες που κατευθύνονται απευθείας στο :numref:`chap_diffusion` μπορούν να παραλείψουν τη συνεχή συζυγή μέθοδο (:numref:`sec_mdl-adjoint-method`) και τη βέλτιστη μεταφορά (:numref:`sec_mdl-ot-connection`) σε μια πρώτη ανάγνωση. Τα περισσότερα πειράματα εδώ ελέγχουν τους δειγματολήπτες σε διανυσματικά πεδία κλειστής μορφής, ώστε τα σφάλματα διακριτοποίησης να απομονώνονται καθαρά. Προϋποθέτουμε την ιδιοανάλυση (:numref:`sec_mdl-eigendecompositions`), τους ιακωβιανούς πίνακες (:numref:`subsec_mdl-jacobian`) και τη δέσμευση γκαουσιανών κατανομών, χωρίς θεωρία μέτρου.

<!--en:5f1d3268-->
## Συμβολισμός {.unnumbered}

<!--en:a2267486-->
Στον :numref:`tab_mdl-dyn-notation` παρατίθενται τα σύμβολα που επανεμφανίζονται από τη μία ενότητα στην επόμενη. Κάθε ενότητα επαναδιατυπώνει όσα χρειάζεται και ορίζει τα γράμματα που χρησιμοποιεί μόνο τοπικά. Όπου ένα γράμμα στον πίνακα έχει δύο σημασίες, η αντίστοιχη γραμμή διευκρινίζει πού ισχύει καθεμία.

<!--en:78248bb3-->
:Συμβολισμοί για το κεφάλαιο της δυναμικής.

<!--en:969fc472-->
| Σύμβολο | Σημασία | Πρώτη εμφάνιση |

<!--en:812595bb-->
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | κατάσταση, η χρονική της παράγωγος | :numref:`sec_mdl-odes-solvers` |

<!--en:b5c29849-->
| $\mathbf x_0$ | κατάσταση στο $t=0$: η αφετηρία μιας τροχιάς· σε διαδικασία προσθήκης θορύβου, ένα σημείο δεδομένων | :numref:`sec_mdl-odes-solvers` |

<!--en:ad7aa4f0-->
| $\mathbf f(\mathbf x,t)$ | διανυσματικό πεδίο μιας ODE· ολίσθηση μιας στοχαστικής διαφορικής εξίσωσης (SDE) | :numref:`sec_mdl-odes-solvers`· :numref:`sec_mdl-sdes` |

<!--en:ffce713d-->
| $\Phi_t$· $\Phi_{s\to t}$ | απεικόνιση ροής, $\Phi_t(\mathbf x_0)=\mathbf x(t)$· η απεικόνιση από την κατάσταση τη χρονική στιγμή $s$ στην κατάσταση τη χρονική στιγμή $t$ | :numref:`sec_mdl-odes-solvers` |

<!--en:5ba1410a-->
| $L$ | σταθερά Lipschitz του $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:eaf73320-->
| $T$ | τελικός χρόνος (ορίζοντας) | :numref:`sec_mdl-odes-solvers` |

<!--en:1d00be30-->
| $\mathbf A$· $\lambda_j=a_j+\mathrm i\,b_j$· $\mathbf V$, $\boldsymbol\Lambda$ | πίνακας γραμμικού πεδίου $\dot{\mathbf x}=\mathbf A\mathbf x$· οι ιδιοτιμές του· πίνακας ιδιοδιανυσμάτων, διαγώνιος πίνακας ιδιοτιμών | :numref:`sec_mdl-odes-solvers` |

<!--en:4fe1fce3-->
| $\lambda$ | ιδιοτιμή του $\mathbf A$ ή ενός ιακωβιανού πίνακα· στους δειγματολήπτες αντίστροφου χρόνου, ο πολλαπλασιαστής $\lambda g$ του πλάτους θορύβου που εγχέουν | :numref:`sec_mdl-odes-solvers`· :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:6d5a6d1a-->
| $\mathbf K$ | πίνακας $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ της περιστροφής $\dot{\mathbf x}=\mathbf K\mathbf x$ | :numref:`sec_mdl-odes-solvers` |

<!--en:0435ba08-->
| $\mathbf J$ | ιακωβιανός πίνακας του $\mathbf f$ | :numref:`sec_mdl-odes-solvers` |

<!--en:010cff50-->
| $\mathbf x^\star$ | σταθερό σημείο ενός πεδίου, $\mathbf f(\mathbf x^\star)=\mathbf 0$· σε ροή κλίσης, κρίσιμο σημείο της απώλειας | :numref:`sec_mdl-odes-solvers` |

<!--en:f0264de4-->
| $\mathbf u(t)$, $\mathbf B$ | είσοδος και ο πίνακάς της, στη σχέση $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ | :numref:`sec_mdl-odes-solvers` |

<!--en:39bf118f-->
| $h$, $t_n=nh$, $\mathbf x_n$ | μέγεθος βήματος (γράφεται $\Delta t$ στις :numref:`sec_mdl-sdes` και :numref:`sec_mdl-fokker-planck-probability-flow`), χρονικό πλέγμα, κατάσταση στο $t_n$ (ακριβής ή επανάληψη επιλυτή) | :numref:`sec_mdl-odes-solvers`· :numref:`sec_mdl-euler-runge-kutta` |

<!--en:1ec22aa7-->
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | ακριβές βήμα με σταθερή είσοδο στο διάστημα $h$, $\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |

<!--en:13ffa0e2-->
| $R(z)$, $z=h\lambda$ | συνάρτηση ευστάθειας ενός επιλυτή | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:faee3d21-->
| $\varepsilon_n$ | ολικό σφάλμα $\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |

<!--en:abda2338-->
| $\mathcal L$, $\eta$, $\mathbf H$ | απώλεια, ρυθμός μάθησης, εσσιανός πίνακας | :numref:`sec_mdl-odes-solvers`· :numref:`sec_mdl-euler-runge-kutta` |

<!--en:303f859c-->
| $N$ | πλήθος βημάτων έως τον τελικό χρόνο: βήματα επιλυτή $n=1,\ldots,N$ με $Nh=T$ (οι δύο πρώτες ενότητες γράφουν επίσης $n$ για αυτό το πλήθος)· στην :numref:`sec_mdl-score-matching-diffusion-flow` δηλώνει επίσης τις στάθμες θορύβου $t=1,\ldots,N$ του DDPM | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:cd91af6e-->
| $\boldsymbol\theta$ | παράμετροι του δικτύου | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:80068c08-->
| $\mathbf a(t)$ | συζυγής κατάσταση | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:7240586f-->
| $p_t$ | πυκνότητα της κατάστασης τη χρονική στιγμή $t$ | :numref:`sec_mdl-neural-odes-cnf` |

<!--en:4bc87d8f-->
| $\boldsymbol\epsilon$ | στην :numref:`sec_mdl-neural-odes-cnf`, το τυχαίο διάνυσμα ελέγχου του εκτιμητή ίχνους· από την :numref:`sec_mdl-sdes` και εξής, τυπικός γκαουσιανός θόρυβος, όπως στο $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$, τον οποίο η :numref:`sec_mdl-flow-matching-transport` γράφει επίσης ως $\mathbf x_1$, το άκρο του θορύβου | :numref:`sec_mdl-neural-odes-cnf`· :numref:`sec_mdl-sdes` |

<!--en:5d65b758-->
| $\mathbf X_t$ ($X_t$ σε μία διάσταση) | κατάσταση στοχαστικής διαδικασίας τη χρονική στιγμή $t$, τυχαία μεταβλητή· το $\mathbf x$ είναι μια τιμή που λαμβάνει | :numref:`sec_mdl-sdes` |

<!--en:67e1a8a6-->
| $\mathbf W_t$ | κίνηση Brown | :numref:`sec_mdl-sdes` |

<!--en:38783c60-->
| $g$, $g(t)$· $\mathbf G$ | πλάτος θορύβου μιας SDE (ο συντελεστής διάχυσής της), σταθερό ή χρονικά μεταβαλλόμενο· πίνακας θορύβου | :numref:`sec_mdl-sdes` |

<!--en:7745aba9-->
| $\theta$ | ρυθμός της διαδικασίας OU $dX=-\theta X\,dt+g\,dW$· στο βαθμωτό παράδειγμα από την :numref:`sec_mdl-neural-odes-cnf`, η παράμετρος της $\dot x=\theta x$ | :numref:`sec_mdl-neural-odes-cnf`· :numref:`sec_mdl-sdes` |

<!--en:b708859e-->
| $\alpha_t$, $\sigma_t$ | συντελεστής μέσης τιμής και τυπική απόκλιση της $\mathbf X_t$ δοθείσας της $\mathbf X_0$· το $\sigma_t$ είναι η στάθμη θορύβου | :numref:`sec_mdl-sdes` |

<!--en:9116a1ed-->
| $\phi$ | ομαλή συνάρτηση της κατάστασης: η συνάρτηση στο λήμμα του Itô και η συνάρτηση δοκιμής πίσω από την εξίσωση Fokker–Planck (αλλού γωνία) | :numref:`sec_mdl-sdes` |

<!--en:fcaf06cd-->
| $\psi$ | ομαλό βαθμωτό πεδίο, στα προκαταρκτικά του διανυσματικού λογισμού | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d47a0041-->
| $\mathbf s_t=\nabla\log p_t$· $\mathbf s_{\boldsymbol\theta}$ | score· εκπαιδευμένο score | :numref:`sec_mdl-fokker-planck-probability-flow`· :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0d1ec1c3-->
| $\mathbf u_t$· $\mathbf u_{\boldsymbol\theta}$ | ταχύτητα που μεταφέρει την $p_t$ (ταχύτητα ροής πιθανότητας), άσχετη με την είσοδο $\mathbf u(t)$· εκπαιδευμένη ταχύτητα | :numref:`sec_mdl-fokker-planck-probability-flow`· :numref:`sec_mdl-flow-matching-transport` |

<!--en:89139d0b-->
| $\mathbf j$ | ρεύμα πιθανότητας | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:fff21276-->
| $\bar t=T-t$ | ανεστραμμένος χρόνος | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:2518d8d3-->
| $w_k$, $r_k(\mathbf x)$, $v_k$ | βάρη μείγματος, βαθμοί ευθύνης, διακυμάνσεις συνιστωσών | :numref:`sec_mdl-fokker-planck-probability-flow` |

<!--en:d7526930-->
| $\beta(t)$· $\beta_t$, $\bar\alpha_t$ | ρυθμός της SDE διατήρησης διακύμανσης· πρόγραμμα θορύβου του DDPM, περίπου ίσο με το $\beta(t)$ επί το βήμα (γράφεται $\beta_k$ στην :numref:`sec_mdl-sdes`), και το σωρευτικό γινόμενο $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$, το οποίο ισούται με το $\alpha_t^2$ μας | :numref:`sec_mdl-sdes`· :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:c6687a99-->
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | συντεταγμένες DDIM: το επανακλιμακωμένο σημείο $\mathbf x_t/\sqrt{\bar\alpha_t}$ και ο λόγος θορύβου προς σήμα $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:0175a508-->
| $w(t)$· $\gamma$ | βάρος της στάθμης θορύβου $t$ στην απώλεια· κλίμακα καθοδήγησης | :numref:`sec_mdl-score-matching-diffusion-flow` |

<!--en:32b140c1-->
| $\pi$ | σύζευξη: από κοινού κατανομή ζευγών δεδομένων και θορύβου (ονομάζεται επίσης αντιστοίχιση ζευγών) | :numref:`sec_mdl-flow-matching-transport` |

<!--en:cc94fe75-->
| $\mathrm i$, $\mathbf I$ | φανταστική μονάδα (όρθια γραφή), μοναδιαίος πίνακας | σε όλο το κεφάλαιο |

<!--en:109c4cb5-->
Δυναμική: διαφορικές εξισώσεις, στοχαστικές ροές και μεταφορά<br>**ODE και επιλυτές · Neural ODE · SDE κατά Itô · ΜΔΕ Fokker–Planck · ταίριασμα score · ταίριασμα ροής**

<!--en:525812b2-->
::: {.slide title="Γιατί η βαθιά μάθηση χρειάζεται δυναμική συνεχούς χρόνου"}

<!--en:e02fdbdc-->
[Κίνητρο]{.kicker}

<!--en:739b4546-->
- **Αρχιτεκτονικές και βελτιστοποιητές ως βήματα Euler:** Ένα μπλοκ ResNet $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$ ($h=1$) και η κατάβαση κλίσης $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$ ($h=\eta$) αποτελούν εμπρόσθια βήματα Euler μιας ODE, με όριο $\eta < 2/\lambda_{\max}(\mathbf{H})$.

<!--en:d38a9c2d-->
- **Παραγωγική δειγματοληψία μέσω αντιστροφής του θορύβου:** Η προσθήκη ωθήσεων Brown ($\sim \sqrt{dt}$) εξομαλύνει την $p_t(\mathbf{x})$ ντετερμινιστικά μέσω της μερικής διαφορικής εξίσωσης Fokker–Planck, η οποία αντιστρέφεται από την $\mathcal{N}(\mathbf{0}, \mathbf{I})$ πίσω στην $p_{\text{data}}$.

<!--en:52e627fa-->
::: {.slide title="Ο μαθηματικός οδικός χάρτης τριών σταδίων του Κεφαλαίου §{num:chap_mdl-dynamics}"}

<!--en:c8dfc67f-->
[Αρχιτεκτονική του κεφαλαίου]{.kicker}

<!--en:6cc56c3f-->
- **Στάδιο 1: Ντετερμινιστικές ODE και ροές (§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}):** Μοναδικότητα Picard–Lindelöf, εκθετικό πίνακα $e^{\mathbf{A}t}$, ευστάθεια Runge–Kutta $R(h\lambda)$, συνεχής συζυγής ODE και κανόνας ίχνους του Liouville $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$.

<!--en:fd6d1ff6-->
- **Στάδιο 2: Στοχαστικός λογισμός και ροή πυκνότητας (§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}):** Τετραγωνική μεταβολή $(dW)^2 = dt$, λήμμα του Itô, γκαουσιανοί πυρήνες OU, εξίσωση Fokker–Planck, αντίστροφη SDE του Anderson και ODE ροής πιθανότητας.

<!--en:6aa66c40-->
- **Στάδιο 3: Μάθηση παραγωγικών πεδίων (§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}):** Ταίριασμα score με αποθορυβοποίηση του Vincent, τύπος του Tweedie, DDPM/DDIM, ταίριασμα ροής υπό συνθήκη και Reflow.

<!--en:23ef19e0-->
::: {.slide title="Συγκεκριμένα προβλήματα αναφοράς που διατρέχουν το κεφάλαιο"}

<!--en:05adf916-->
[Παιδαγωγικός άξονας]{.kicker}

<!--en:eee4fa07-->
- **Γραμμικές και δύσκαμπτες ODE:** Η επίπεδη σπειροειδής καταβόθρα ($\lambda = -0.5 \pm \mathrm{i}$) και η δύσκαμπτη απόσβεση δύο ρυθμών ($\mathrm{diag}(-50, -1)$) ελέγχουν το $e^{\mathbf{A}t}$, την τάξη της RK4, τις συζυγείς μεθόδους και τα ανώτατα όρια βήματος των ρητών μεθόδων.

<!--en:0f0792e5-->
- **Στοχαστικά και πολυκορυφικά προβλήματα αναφοράς:** Η SDE Ornstein–Uhlenbeck ($dX = -\theta X\,dt + g\,dW$) και το δικορυφικό μείγμα γκαουσιανών ελέγχουν τους ακριβείς πυρήνες μετάβασης, τις συναρτήσεις score, τις αντίστροφες SDE και τους διασκελισμούς του DDIM.

<!--en:83aba0c8-->
- **Δισδιάστατο πρόβλημα μεταφοράς:** Το σύνολο δύο ημισελήνων σε ζεύξη με την $\mathcal{N}(\mathbf{0}, \mathbf{I})$ ελέγχει τα τεμνόμενα ευθύγραμμα τμήματα, το κάτω όριο $C$ του ταιριάσματος ροής υπό συνθήκη και την ευθυγράμμιση μέσω Reflow.

<!--en:3cbdd1b1-->
::: {.slide title="Ενοποιητικές εξισώσεις: σωματίδια, πυκνότητες, αντιστροφή"}

<!--en:39418420-->
[Βασικό λεξικό]{.kicker}

<!--en:9e3e68f4-->
- **Εμπρόσθια και αντίστροφη SDE:** Η $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ αντιστρέφεται μέσω της $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$.

<!--en:30d78ab6-->
- **Ντετερμινιστική ODE ροής πιθανότητας:** Η $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ μοιράζεται όλες τις περιθώριες κατανομές $p_t(\mathbf{x})$.

<!--en:ea5f1305-->
- **Βασική ταυτότητα:** Η αναδιατύπωση $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ μετατρέπει τη λαπλασιανή διάχυση σε ντετερμινιστική μεταφορά κατά μήκος του πεδίου score.

<!--en:09587a8c-->
::: {.slide title="Προαπαιτούμενα και διαδρομές ανάγνωσης στο Κεφάλαιο §{num:chap_mdl-dynamics}"}

<!--en:123f19cf-->
[Οδηγός μελέτης]{.kicker}

<!--en:dcabe51c-->
- **Μαθηματικά προαπαιτούμενα:** Ιδιοανάλυση και φασματικές νόρμες (§{chap_mdl-linear-algebra}), ιακωβιανοί πίνακες πολλών μεταβλητών, απόκλιση πεδίου και ολοκλήρωση κατά παράγοντες (§{chap_mdl-calculus}), καθώς και δεσμευμένες αναμενόμενες τιμές γκαουσιανών κατανομών (§{chap_mdl-probability-statistics}). Δεν απαιτείται θεωρία μέτρου.

<!--en:f4de0fea-->
- **Διαδρομή βελτιστοποίησης και μοντέλων χώρου καταστάσεων (§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}):** Καλύπτει την ακριβή διακριτοποίηση συγκράτησης μηδενικής τάξης για μοντέλα χώρου καταστάσεων (Mamba/S4), τη μεταβατική αύξηση μη κανονικών πινάκων στην ορμή και την αριθμητική δυσκαμψία στην κατάβαση κλίσης.

<!--en:07b6eb34-->
- **Σύντομη διαδρομή προς τα μοντέλα διάχυσης και ροής:** Μελέτη των **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}** για ροές και επιλυτές Runge–Kutta, της **§{sec_mdl-sdes}** για το λήμμα του Itô και τον πυρήνα Ornstein–Uhlenbeck, της **§{sec_mdl-fokker-planck-probability-flow}** για τις SDE αντίστροφου χρόνου και την ODE ροής πιθανότητας, και των **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** για το ταίριασμα score και ροής.

<!--en:6fc2ec71-->
- **Προαιρετικές εμβαθύνσεις:** Η συνεχής συζυγής μέθοδος (**§{sec_mdl-neural-odes-cnf}**) και η θεωρία βέλτιστης μεταφοράς Wasserstein (**§{sec_mdl-flow-matching-transport}**) μπορούν να παραλειφθούν σε μια πρώτη ανάγνωση με κατεύθυνση την παραγωγή εικόνων.
