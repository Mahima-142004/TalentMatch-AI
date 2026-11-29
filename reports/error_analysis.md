# TalentMatch AI - Error Analysis

## Overall results

- Test records: 3000
- Correct predictions: 1989
- Incorrect predictions: 1011
- Error rate: 33.70%

## Error distribution

```text
        label predicted_label  count
Potential Fit          No Fit    558
     Good Fit          No Fit    163
     Good Fit   Potential Fit    116
       No Fit   Potential Fit    107
Potential Fit        Good Fit     47
       No Fit        Good Fit     20
```

## Five incorrect prediction examples

### Case 1

- Actual: Potential Fit
- Predicted: No Fit
- Error type: Possible false rejection: Potential Fit classified as No Fit.

**Resume excerpt:**

Career FocusAccomplished and results oriented Investment professional with strong leadership and interpersonal skills who adds energy and value to an organization's quest for excellence. Summary of SkillsInternet and Microsoft Office - MS Word, MS Power Point, MS Excel, Pivot Tables, Spreadsheets,Macros.* Business Objects, Lombardi, Eagle Accounting System, PEGA, DRAS, Workbench.Account reconciliationsDetail-orientedVariance analysisDetail-orientedAnalyticalExpert in MS Office SuiteAccount reconciliation expertEffective time managementComplex problem solvingSuperior research skills Professional Experience09/2012to10/2015Investment AccountantAmerican Modern Insurance Group|Birmingham,AL,Recon...

**Job description excerpt:**

JOB TITLE: Business Analyst Does using data science to solve business problems sound intriguing? Enjoy working collaboratively with diverse teams? Analytical, strategic and tech savvy? Then working within our Credit Services Team at Spectrum may be a great fit for you. At Spectrum, we keep more than 32 million customers connected across our 41-state footprint. Our Credit Services Team uses advanced analytics and data science to develop credit solutions for our mobile and cable customers. Our customer-centric approach to finding solutions helps deliver the exceptional services and experiences Spectrum is known for. BE PART OF THE CONNECTION As a Business Analyst in the Credit Services departm...

### Case 2

- Actual: Good Fit
- Predicted: No Fit
- Error type: False rejection: Good Fit classified as No Fit.

**Resume excerpt:**

Professional SummaryI have a proven ability to establish high levels of credibility and positive rapport with partners, senior administrative staff, and clientele while maintaining a highly proficient level in in data collection and analysis for tax preparation and program audits. I am able to combine working knowledge of audit program details to provide assurance of the financial statements. I seek opportunities that involve accounting and financial analysis positions that allow me to efficiently and effectively use my skills learned from public accounting. SkillsFiscal budgeting knowledgeCash flow analysisERP (Enterprise Resource Planning) softwareAccount reconciliation specialistBudget an...

**Job description excerpt:**

Our client is growing small-mid size insurance firm looking for an up and coming Accounting Analyst to join their team. This position is going to require a hands-on creative individual who wants to break into the accounting space and mesh their skills with ad-hoc projects ranging from automation to data analytics. Our client is known for fast internal promotions, exceptional training, and huge potential to learn from industry leaders. The ideal candidate is going to be able to think outside the box, look for creative solutions to problems, and who will be comfortable with a hybrid 2-3 day in office position. Job Duties: Perform ad-hoc accounting task. Bookeeping, invoices, AP, AR, month-end ...

### Case 3

- Actual: Potential Fit
- Predicted: Good Fit
- Error type: Overestimation: Potential Fit classified as Good Fit.

**Resume excerpt:**

SummaryI am an accounting professional looking for the opportunity for a career change to work in Human Resources. I have plenty experience working in fast paced environments demanding strong organizational, technical and interpersonal skills. Possess excellent written and verbal communication. I am detail-oriented and resourceful in completing all job duties as well as able to multi-task effectively. Capabilities include but not limited to: Organization/Self-Management: Strong attention to detail, able to prioritize workflow. Dedicated, professional attitude; motivated to obtain best results possible, able to identify clients' needs A decision-maker and well organized, resourceful and able ...

**Job description excerpt:**

Shifts: Mon Fri 8-5 (HYBRID onsite)3 month contract (No extensions)Start Date: 952023 Day-to-Day:Reviews, analyzes, reconciles, and interprets financial results in lower risk areas with business managers. Maintains a basic understanding of financial systems and data elements. Assists in the preparation of management reporting and analytical tools. Researches financial anomalies and makes corrections as necessary. Participates in the monthly financial statement close for assigned entity, division, profit center, or cost center Monitors compliance of processes, transactions, and balances with accounting and finance policies. Must Haves:1 year with a Fortune 500multi-national consumer product c...

### Case 4

- Actual: Good Fit
- Predicted: Potential Fit
- Error type: Underestimation: Good Fit classified as Potential Fit.

**Resume excerpt:**

SummaryTo obtain a challenging and rewarding accounting position that will permit the use of my skills, knowledge and education to maximize my full potential while developing additional knowledge and abilities HighlightsSAP AS400 CAMS Microsoft Office Suite Experience2013to02/2014AccountantThe Southern Company–Albany,GA,Approved and set up new capital jobs into JDE Entering all new assets into JDE and CAMS (upon completion of job) Keeping track of spending to ensure budget compliance Maintaining files for CIP and ensured proper documentation once job was completed.2.Finance Tag Working with admin managers to remain within budget relating to expenses Acting as a "go-to" person when questions ...

**Job description excerpt:**

At Oregon Specialty Group the Accounting & Payroll department is crucial to this mission because we serve the OSG partners, leadership team and employees. We do this by maintaining internal controls to safeguard assets, ensure financial data integrity and adhere to applicable laws and regulations, providing accurate and appropriate payment for goods and services to vendors and employees, and producing timely, comprehensive and accurate financial reports and data.Currently we are looking for a Staff Accountant at our business office downtown Salem, Oregon. Position OverviewThe Staff Accountant is key to department success because they ensure accuracy, efficiency and compliance within the depa...

### Case 5

- Actual: No Fit
- Predicted: Potential Fit
- Error type: Overestimation: No Fit classified as Potential Fit.

**Resume excerpt:**

Professional SummaryExperienced Data Analyst committed to maintaining cutting edge technical skills and up-to-date industry knowledge. SkillsPython and R proficientTableau, Power BISQL, MySQL, HadoopMicrosoft Excel proficientExcellent communication skillsPhotoshop, SharePoint, Adobe Creative SuiteHTML5, CSS3, JavaScriptJava, AndroidExcellent problem-solving abilities Work History01/2018toPresentData Analyst–Long Island City,,Implementing data pre-processing using python to clean a dataset containing over million entries and generating valuable insights from the clean dataset through visualizations.Using Natural Language Processing toolkit- NLTLK package to perform topic segmentation and anal...

**Job description excerpt:**

Company Overview DocuSign helps organizations connect and automate how they agree. Our flagship product, eSignature, is the worlds #1 way to sign electronically on practically any device, from virtually anywhere, at any time. Today, more than a million customers and a billion users in over 180 countries use DocuSign to accelerate the process of doing business and simplify peoples lives. What you'll do Our Engineering and Tech Operations team builds and operates complex solutions for global business challenges that cross cultures, legal jurisdictions, and impacts millions of people and businesses every day. We hire people with a broad set of skills and people who want to work on creating neve...

## Possible root causes

- Class imbalance: No Fit examples dominate the dataset.
- Dataset distribution shift: training and test data come from different sources.
- Keyword limitations: TF-IDF and vocabulary-based features may miss synonyms and transferable skills.
- Context limitations: skill counts do not fully capture proficiency or practical experience.
- Label uncertainty: generated dataset labels may not represent verified recruiter decisions.

## Potential improvements

- Review class weights and decision thresholds.
- Add semantic skill matching and synonym handling.
- Improve mandatory and preferred requirement extraction.
- Evaluate on a manually reviewed, representative dataset.
- Monitor class-wise performance and distribution drift.
