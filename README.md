# Бинарная классификация отклика клиентов на банковский депозит
Проектный практикум УрФУ - команда 12

Описание кейса: необходимо предсказать, согласится ли клиент
открыть срочный вклад по итогам телемаркетинговой кампании,
используя демографические признаки, историю контактов и
экономические индикаторы.

Целевая переменная - бинарный отклик на предложение открыть срочный вклад.
объект данных - один клиент банка

Имеющиеся признаки: 
| Variable Name | Role | Type | Demographic | Description (перевод) | Units | Missing Values |
|---|---|---|---|---|---|---|
| `age` | Feature | Integer | Age | Возраст клиента | — | no |
| `job` | Feature | Categorical | Occupation | Тип работы (категориальный: `admin.`, `blue-collar`, `entrepreneur`, `housemaid`, `management`, `retired`, `self-employed`, `services`, `student`, `technician`, `unemployed`, `unknown`) | — | no |
| `marital` | Feature | Categorical | Marital Status | Семейное положение (категориальный: `divorced`, `married`, `single`, `unknown`; примечание: `divorced` означает «разведён или овдовел») | — | no |
| `education` | Feature | Categorical | Education Level | Уровень образования (категориальный: `basic.4y`, `basic.6y`, `basic.9y`, `high.school`, `illiterate`, `professional.course`, `university.degree`, `unknown`) | — | no |
| `default` | Feature | Binary | — | Есть ли кредит в состоянии дефолта? (`yes` / `no`) | — | no |
| `balance` | Feature | Integer | — | Средний годовой баланс | евро | no |
| `housing` | Feature | Binary | — | Есть ли ипотечный кредит? (`yes` / `no`) | — | no |
| `loan` | Feature | Binary | — | Есть ли личный кредит? (`yes` / `no`) | — | no |
| `contact` | Feature | Categorical | — | Тип канала связи при контакте (категориальный: `cellular`, `telephone`, `unknown`) | — | yes |
| `day` | Feature | Integer | — | День месяца последнего контакта | — | no |
| `month` | Feature | Categorical | — | Месяц последнего контакта в году (категориальный: `jan`, `feb`, `mar`, …, `nov`, `dec`) | — | no |
| `duration` | Feature | Integer | — | Длительность последнего контакта | секунды | no |
| `campaign` | Feature | Integer | — | Количество контактов с данным клиентом в рамках текущей кампании (включая последний контакт) | — | no |
| `pdays` | Feature | Integer | — | Число дней, прошедших после последнего контакта с клиентом в рамках предыдущей кампании (`-1` означает, что клиента ранее не контактировали) | — | no |
| `previous` | Feature | Integer | — | Количество контактов с данным клиентом до текущей кампании | — | no |
| `poutcome` | Feature | Categorical | — | Результат предыдущей маркетинговой кампании (категориальный: `unknown`, `other`, `failure`, `success`) | — | no |
| `y` | Target | Binary | — | Подписался ли клиент на срочный вклад? (`yes` / `no`) — целевая переменная | — | no |
