Radoslav Jochman, 2. semester, 2022/2023, NPRG031 Programování 2
# Zadanie
Vytvorenie hry piškvorky a implementácia algoritmov schopných ich hrania.

# Algoritmus
Prvý algoritmus, ktorý som naimplementoval je monte carlo tree search, teda prehľadávanie stavového priestoru. Pre zvolený počet prehľadávaní opakujeme nasledujúce 4 kroky:
1. **Selection** - hľadanie nody, ktorá ešte nie je úplne expandnutá, teda nevyskúšali sme všetky možné ťahy, pričom sa posúvame po strome podľa najvyššej UCB hodnoty synov (Upper Confidence Bound) pričom  UCB vypočítame ako
$q+C *\sqrt{\frac{\log(n_p)}{n_{c}}}$, kde 
$q=1-(\frac{v_c}{n_c}+1)/2$
C je parameter
$n_p$ je počet návštev rodiča
$n_c$ je počet návštev syna, pre ktorého počítame UCB
$v_c$ je hodnota (počet výhier - počet prehier pri použití tohto ťahu) syna pre ktorého počítame UCB
2. **Expansion** - vybratie náhodného ťahu, ktorý zahráme a uloženie nového stavu ako syna východzieho stavu, ktorý expandujeme
3.  **Simulation** - simulovanie náhodnej hry so začiatkom v stave do ktorého sme expandli, bez ukladania stavov zaujíma nás len výsledok
4. **Backpropagation** - vraciame sa od začiatku simulovanej hry až do koreňa a pre každú nodu zvyšujeme počet návštev a upravujeme hodnotu podľa výsledku
Na konci získavame odhad pravdepodobnosti výhry pri zahraní každého ťahu pre daný stav ako primer počtu návštev jednotlivých synov koreňa.

Druhý algoritmus, ktorý som implementoval je alpha zero algoritmus, ktorý využíva neurónovú sieť a upravený monte carlo tree search. Úprava MCTS spočíva v tom, že pri expandovaní neexpandujeme len 1 možný ťah ale všetky a do každého potomka si ukladáme akú pravdepodobnosť nám pre tento ťah určila neurónová sieť . Zároveň sme odstránili simulovanie náhodnej hry a  jednotlivé stavy hodnotíme pomocou neurónovej siete. Upravili sme aj výpočet UCB nasledovne
 $q+C * c_p *\frac{\sqrt{n_p}}{n_c+1}$, kde 
 $c_p$ je pravdepodobnosť s ktorou sa dostaneme do rodiča
 Výstupom je znova odhad pravdepodobnosti výhry ale založený na našej neurónovej sieti. Zapamätáme si v akom stave sme boli, aký hráč bol na ťahu a aké pravdepodobnosti nám určilo naše hľadanie. Teraz vyberieme náhódný ťah s pravdepodobnosťou vybratia konkrétneho ťahu podľa pravdepodobnosti výhry a zahráme ho. Tento proces opakujeme kým hra neskončí. Spätne prejdeme všetky dvojice ťah, stav a priradíme im -1 ak hrač, ktorý tento ťah zahral prehral a +1 ak vyhral. Ak nastala remíza priradíme 0. Takto odohráme zadaný počet hier pričom si vždy ukladáme stavy, pravdepodobnosti určené neuronkou a výsledok hry. Tento dataset následne využijeme na trénovanie našej neurónovej siete. A proces opakujeme.
Využívame residual neural network s convolution vrstvami, pričom stav vždy zakódujeme do tvaru $3*n*n$, kde prvá dimenzia reprezentuje 3 matice obsahujúce len 0 a 1. Pričom prvá má 1 na pozícii, kde pôvodná matica obsahovala -1 inak 0. Analogicky pre zvyšné 2 matice a 0 a 1.
# Objektový návrh
**1. Game** 
- simuluje hru, kontroluje, či existuje výherca
- ***Tensor GetNextState(Tensor state, int action)*** - na základe aktuálneho stavu a zahraného ťahu vráti nový stav
- ***Tensor GetValidMoves(Tensor state)*** - na základe aktuálneho stavu vráti tensor vyplnený true false podľa to či je daný ťah možný alebo nie
- ***bool CheckWinner(Tensor state, int action)*** - skontroluje, či stav po ńaslednom ťahu má výhercu, ak ańo vráti true inak false
- ***bool GetTerminated(Tensot state, int action)*** - skontroluje, či sa po následnom ťahu hra skončila, či už výhrou alebo zaplnením celej hracej plochy
- ***Tensotr ChangePerspectvie(Tensor state, )*** - na základe stavu vráti rovnaký stav s prehodenými znakmi X a O
- ***void PrintBoard(Tensor state)*** - vykreslí hraciu plochu

**2. MCTS**
- zabezpečuje prehľadávanie stavového priestoru pomocou monte carlo tree search algoritmu.
- ***Tensor Serach(Tensor state)*** - vykoná zadaný počet prehľadávaní a vráti odhad pravdepodobnosti výhry z daného stavu za použitia každého možného ťahu

**3. Node**
- reprezentuje jednotlivé stavy v MCTS a vykonáva na nich operácie
- ***bool IsFullyExpanded*** - vráti true ak je daná noda plne expandnutá, boli vyskúšané všetky možné ťahy z tohto stavu
- ***double GetUcb(Node child)*** - vráti UCB syna
- ***Node Select()*** - nájde a vráti syna s najväčšou hodnotou UCB
- ***Node Expand()*** - vyberie náhodný možný ťah, pre ktorý vytvorí syna danej nody a vráti tohto syna
- ***int Simulate()*** -  simuluje náhodnú hru so začiatkom v tejto node a vráti výhercu tejto hry. Nevytvára nové nody, hru len simuluje.
- ***void Backpropagate(int value)*** vracia sa od tejto nody až ku koreňu a zvyšuje počet navštívení každej nody a upravuje jej hodnotu podľa value

**4. NNMCTS**
- upravený MCTS využívajúci neurónovú sieť
- ***Tensor Search(Tensor state)*** - vykoná zadaný počet prehľadávaní, pričom na ohodnotenie jednotlivých stavov využíva neurónovú sieť, nesimuluje hry. Vráti odhad pravdepodobnosti výhry z daného stavu za použitia každého možného ťahu

**5. NNNode**
- upravená Node pre potreby NNMCTS
- ***bool IsFullyExpanded()*** - vráti true ak noda už bola expandnutá inak false
- ***double GetUcb(NNNode child)*** - vráti UCB syna za použitia vzorca pre AlphaZero algoritmus
- ***NNNNode Select()*** - nájde a vráti syna s najväčšou hodnotou UCB
- ***NNNode Expand(Tensor policy)*** - zahrá všetky možné ťahy, vytvorí synov tejto nody do ktorých uloží neurónkou predpovedanú pravdepodobnosť zvolenia daného ťahu a vráti tohto syna
- ***void Backpropagate(int value)*** - vracia sa od tejto nody až ku koreňu a zvyšuje počet navštívení každej nody a upravuje jej hodnotu podľa value

**6. Encoder**
- Zakóduje stav hry do podoby vhodnej pre našu neurónovú sieť
- ***Tensor Encode(Tensot state)*** - zákoduje stav hry do podoby vhodnej pre našu neurónovú sieť

**7. ResBlock**
- reprezentuje residual bloky našej neurónovej siete skladá sa z 2 2D convolution layerov a 2 batch normalisation layerov.
- ***Tensor forward(Tensor x)*** - vykonáva forward prechod neurónkou, pričom aplikuje princíp residual neuróniek, teda možnosť nepoužiť tento blok

**8. ResNet***
- hlavná trieda neurónovej siete, obsahuje základnú vstupnú convolution vrstvu, zadaný počet ResBlockov následne sa rozvetvuje do dvoch sekvenčných modelov, jeden predikuje ohodnotenie stavu hry a druhý predikuje najlepší ťah.
- ***Tuple<Tensor, Tensor> forward(Tensor input)*** - vykonáva forward prechod celou neurónkou vrátane residual blokov

**9. AlphaZero**
- ***Tuple<Tensor, Tensor, Tensor> SelfPlay()*** - hraje hru sám proti sebe za využitia NNMCTS a ukladá jednotlivé stavy, pravdepodobnosti ťahov a hráča, ktorý daný ťah spravil. Po skončení hry ohodnotí jednotlivé ťahy na základe toho, ktorý hráč ich zahral. Výstupom je trojica stavy, predpoveď ťahov, ohodnotenie ťahov.
- ***void Train(Tensor statesMemory, Tensor probsMemory, Tensor valueMemory)*** - rozdelí dataset do batchov, zamieša s nimi a vykoná forward prechod neurónkov, vypočíta loss a vykoná backward prechod
- ***void Learn()*** - zahrá zadaný počet hier a vytvorí tak dataset, na ktorom vykoná zadaný počet epoch a uloží model, tento proces opakuje zadaný počet krát

**10. UI**
- classa zabezpečujúca user interface
- ***void Start()*** - slúži ako menu, v ktorom si užívateľ zvolí, či chce trénovať alebo hrať a proti komu.
- ***Dictionary<string, double> GetArgs(int action)*** - vypýta si potrebné parametre podľa akcie, ktorú si užívateľ zvolil
- ***int Horner()*** - slúži na načítanie číselného vstupu
- ***NNOponent(Dictionary<string, double> args, string path)*** - spustí hru proti neurónovej sieti, je potrebné aby sa parametre načítaného modelu zhodovali so zadanými hodnotami
- ***void NNTrain(Dictionary<string, double> args)*** - spustí trénovanie neurónovej siete so zadanými parametrami
- ***void NNTrain(Dictionary<string, double> args, string path)*** - pokračuje v trénovaní načítaného modelu, načítaný model musí mať rovnakú topológiu ako je zadaná v argumentoch
-  ***void MonteCarloTreeSearchOpponent(Dictionary<string, double> args)*** - spustí hru proti algoritmu monte carlo tree search
- ***void MCTSNNOponent(Dictionary<string, double> args, string path)*** - spustí hru proti monte carlo tree search, ktorý využíva na hodnotenie stavov neurónovú sieť
# Návod
Po spustení programu si zvolíte jednu z možností a vyplníte jednotlivé parametre:
1. **C** - Určuje ako často sa pri fázy Selection zvolí najlepšia vypočítaná možnosť a ako často sa zvolí objavenie novej možnosti
2. **Number of searches** - určuje koľko stavov sa prejde pri monte carlo tree search
3. **Number of ResBlocks** - určuje počet residual blokov v neurónovej sieti
4. **Number of hidden** - určuje počej neurónov s jednotlivých vrstvách
5. **Number of iteration** - určuje počet generovaných datasetov a trénovaní siete
6. **Number of self plays** - určuje počet zahraných hier v jednej iterácii
7. **Number of epochs** - určuje počet epoch pri jednom tréningu
8. **Batch size** - určuje veľkosť batchu, ktorý sa posiela do neúronovej siete naraz pri tréningu
9. **Temperature** - určuje ako často sa zvolí iný než predikovaný ťah
