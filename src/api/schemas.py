
from pydantic import BaseModel, ConfigDict, Field


class CreditApplication(BaseModel):
    """
    Schéma de validation d'une demande de crédit.
    Les caractéristiques correspondent au dataset German Credit.
    """

    model_config = ConfigDict(extra="forbid")

    # 1. Informations sur le compte bancaire
    checking_account: str = Field(min_length=1)

    # 2. Durée du crédit en mois
    duration: int = Field(gt=0)

    # 3. Historique de crédit
    credit_history: str = Field(min_length=1)

    # 4. Objet du crédit
    purpose: str = Field(min_length=1)

    # 5. Montant du crédit
    credit_amount: int = Field(gt=0)

    # 6. Épargne
    savings: str = Field(min_length=1)

    # 7. Ancienneté professionnelle
    employment: str = Field(min_length=1)

    # 8. Taux de mensualité par rapport au revenu
    installment_rate: int = Field(ge=1, le=4)

    # 9. Situation personnelle
    personal_status: str = Field(min_length=1)

    # 10. Autres débiteurs ou garants
    other_debtors: str = Field(min_length=1)

    # 11. Durée de résidence actuelle
    residence_since: int = Field(ge=1, le=4)

    # 12. Type de propriété
    property: str = Field(min_length=1)

    # 13. Âge du demandeur
    age: int = Field(gt=0)

    # 14. Autres plans de paiement
    other_installment_plans: str = Field(min_length=1)

    # 15. Type de logement
    housing: str = Field(min_length=1)

    # 16. Nombre de crédits existants
    existing_credits: int = Field(ge=1)

    # 17. Profession
    job: str = Field(min_length=1)

    # 18. Nombre de personnes à charge
    dependents: int = Field(ge=1)

    # 19. Téléphone
    telephone: str = Field(min_length=1)

    # 20. Travailleur étranger
    foreign_worker: str = Field(min_length=1)
