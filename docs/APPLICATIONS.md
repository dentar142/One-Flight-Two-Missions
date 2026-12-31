# RadioSafe VLN in repeat inspections

## When the camera reaches the far side of a pier

At the Ticonic Bridge in Maine, an inspector monitored the live image feed and marked images for closer review [1]. Reaching a viewpoint and delivering images on time are distinct outcomes. The AerialVLN benchmark uses the distance from the stopping point to the destination to judge navigation success [2]. Even if two routes reach that point, the radio link can differ along the way.

In our proposed workflow, a crew that needs another view of a repaired bearing compares the expected time with a weak link along the available approaches. Measurements from the previous visit help locate persistent obstructions. New readings help account for interference that has moved. These forecasts depend on location and time, as in the service requirements and analytics described by 3GPP [3, 17].

The crew can file the power readings with the inspection images. In the report’s example, 30 locations require 780 bytes for the cell indices and measurements. At the next visit, the crew would check that the same 32 × 32 grid and six base station identifiers apply before rebuilding the prior. China’s bridge inspection guide calls for an interference survey and a link check [18]. Keeping the readings with the images is our proposed addition to that workflow.

## Which spans need a closer look?

Crews in Kunshan, China, inspected 8,219 transmission towers by drone in 2025 [19]. A utility and its network operator can use the sampling mask to distinguish a span with repeatedly weak measurements from one where low power is only an estimate. The crew can prioritize spans with repeated weak readings while the operator plans further measurements in the gaps. GSMA describes the use of aerial coverage data in inspections [20].

Geographic coverage and time spent below a signal threshold have different denominators. A national coverage target for public air routes [21] cannot be inferred from the fraction of weak slots on a single simulated route.

## What the replay covers

The [simulation](MODEL_NOTES.md) presents two alternatives at each fork on one corridor. It evaluates link quality using radio measurements. No visual observations or language instructions enter the predictor. The replay leaves image delivery, navigation success, obstacles and weather risks untested. A large change in the propagation environment can also invalidate an earlier correction.

On new routes, planned over-the-air trials would compare image delivery rates and inspection times with and without the previous flight’s map. They would also measure latency and communication overhead.

## Sources

Numbers follow the RadioSafe VLN report.

| Reference | Source and location | What the source establishes |
| --- | --- | --- |
| [1] | [U.S. Federal Highway Administration, report FHWA-HRT-21-086, p. 71](https://www.fhwa.dot.gov/publications/research/infrastructure/structures/bridge/21086/21086.pdf#page=85) | During the Ticonic Bridge inspection, an inspector watched the live feed and noted key images. This case motivates a proposed use of the service. |
| [2] | [AerialVLN, ICCV 2023, Sec. 6.1](https://doi.org/10.1109/ICCV51070.2023.01411) | The benchmark measures navigation success by whether the vehicle stops near the destination. We assessed link quality using predefined branches in a separate simulation. |
| [3] | [3GPP TS 22.125, R-6.2-003](https://www.etsi.org/deliver/etsi_ts/122100_122199/122125/19.02.00_60/ts_122125v190200p.pdf) | The standard addresses time-specific network predictions along a planned path. Our replay estimates weak reception at discrete positions. |
| [17] | [3GPP TS 23.288, clause 6.9](https://www.etsi.org/deliver/etsi_ts/123200_123299/123288/18.05.00_60/ts_123288v180500p.pdf) | The standard describes analytics for possible changes in service quality, including the location and time. Our experiment evaluates a radio metric in simulation. |
| [18] | [交通运输部, 交办公路〔2026〕8号](https://xxgk.mot.gov.cn/2020/jigou/glj/202602/t20260226_4200995.html), [trial guide](https://xxgk.mot.gov.cn/2020/jigou/glj/202602/P020260228435553861410.pdf), clauses 5.2.1, 5.3.4 and 6.3.2 | Site surveys consider interference sources. Communication links are checked before work. Periodic and special reports compare inspection findings over time. Storing a radio measurement record alongside the images is our proposal. |
| [19] | [Kunshan municipal report, 6 January 2026](https://www.suzhou.gov.cn/szsrmzf/qxkx/202601/c8465d2948004daeaec32cb384c133b8.shtml) | The 8,219 figure counts towers inspected by drone in 2025. It describes the scale of existing inspection work. Our method was evaluated separately in simulation. |
| [20] | [GSMA, MNO Drone Services Business Models, section 5.11](https://www.gsma.com/solutions-and-impact/industries/smart-mobility/wp-content/uploads/2023/09/MNO_Drone_Services_Business_Models_Whitepaper_20231020.pdf) | GSMA describes a connectivity assessment service based on aerial coverage information. Our study uses a horizontal grid with fixed vertical separations. |
| [21] | [工信厅联通信〔2026〕4号, sections I and II(1)](https://www.miit.gov.cn/zwgk/zcwj/wjfb/yj/art/2026/art_d1cb1667897e4c999a303d110b6691dc.html) | China set a 2027 national target for terrestrial mobile coverage on public low-altitude air routes. A local threshold event in a simulated time slot has a different denominator. |
