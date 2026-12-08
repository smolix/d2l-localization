<!--en:8fb4d2dc-->
# Outils pour l'apprentissage profond

<!--en:8b1ec08f-->
Un notebook qui s'exécute sur un ordinateur portable peut échouer dès que le modèle, le lot ou
le contexte s'agrandit. La décision suivante ne consiste pas automatiquement à acheter l'accélérateur
affichant le débit maximal annoncé. Il faut d'abord déterminer si la charge de travail
tient en mémoire, si elle est limitée par le calcul ou par les transferts de données, et combien coûtera
une expérience menée à son terme. L'entraînement et le service en production imposent ensuite des contraintes différentes :
l'entraînement distribué engendre des coûts de communication entre accélérateurs, tandis que
le service doit en outre respecter des objectifs de latence et de débit tout en conservant en mémoire
l'état persistant du modèle et de la mémoire cache.

<!--en:4bf478ec-->
Cette partie développe ces décisions depuis un simple notebook jusqu'à un système déployé.
Utilisez le tableau suivant pour repérer la section correspondant à votre problème.

<!--en:4b99a004-->
| Tâche | Section | Question principale |

<!--en:73f42508-->
| Exécuter et inspecter le livre localement | :numref:`sec_interactive_development` | Comment organiser le code, l'état et les sorties pour itérer de façon reproductible ? |

<!--en:2303e278-->
| Démarrer sans installation locale | :numref:`sec_hosted_notebooks` | Quel environnement hébergé fournit le framework et l'accélérateur requis ? |

<!--en:2f8f4438-->
| Louer des ressources de calcul | :numref:`sec_cloud_instances` | Quel est le coût total par exécution complète, installation et transfert de données inclus ? |

<!--en:39e3be02-->
| Choisir du matériel | :numref:`sec_hardware_buyers` | La charge de travail tient-elle en mémoire, et sera-t-elle limitée par le calcul, la bande passante mémoire ou l'interconnexion ? |

<!--en:0f6cb96f-->
| Trouver des modèles, des jeux de données et des résultats vérifiables | :numref:`sec_software_ecosystem` | Quels artefacts, implémentations ou bancs d'essai sont reproductibles et dignes de confiance ? |

<!--en:25872e60-->
| Passer l'entraînement à l'échelle | :numref:`sec_training_systems` | Comment partitionner les paramètres, les activations, les données et les communications ? |

<!--en:3b9484b4-->
| Servir un modèle en production | :numref:`sec_model_serving` | Comment interagissent la mise en lots, la latence, le débit et la mémoire cache ? |

<!--en:68228702-->
| Contribuer au livre | :numref:`sec_developers_guide` | Comment les modifications sont-elles testées et maintenues cohérentes à travers quatre frameworks ? |

<!--en:c6cbd04f-->
| Consulter les utilitaires du livre | :numref:`sec_utils` et :numref:`sec_d2l` | Où une classe ou une fonction est-elle définie et documentée ? |

<!--en:d3bb345c-->
Les lecteurs qui construisent un système complet peuvent suivre le tableau de haut en bas. Ceux qui se posent
une question opérationnelle précise peuvent consulter directement la section correspondante.
Les noms de matériel, les tarifs, les interfaces des services en nuage et les versions de bibliothèques évoluent
rapidement ; les sections référencées datent donc ces éléments factuels et privilégient les mesures qui
restent pertinentes lorsque les produits changent. Les pages consacrées aux utilitaires et à l'API `d2l` constituent
des références consultables plutôt qu'une étape du parcours pédagogique.
