"""Kuantum devre kütüphanesi.

Yeni bir devre eklemek için bir fonksiyon yazıp DEVRELER sözlüğüne kaydedin.
Her fonksiyon ölçüm içeren bir QuantumCircuit döndürmelidir.
"""

from __future__ import annotations


def bell_devresi():
    """|Φ+⟩ = (|00⟩ + |11⟩)/√2 – ideal sonuç: yalnızca 00 ve 11, ~%50/%50."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(2, 2, name="Bell")
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


DEVRELER = {
    "Bell devresi (2 qubit)": {
        "olustur": bell_devresi,
        "beklenen": {"00", "11"},  # histogramda koyu gösterilecek ideal sonuçlar
        "aciklama": (
            "Hadamard + CNOT ile iki qubitlik dolanık Bell durumu |Φ+⟩ hazırlanır.\n"
            "İdeal sonuç: yalnızca '00' ve '11' ölçülür, her biri yaklaşık %50.\n"
            "Gerçek donanımda görülen '01' ve '10' sayımları kapı ve ölçüm "
            "hatalarından kaynaklanır; GUI ile donanım bağlantısını test etmek için idealdir."
        ),
    },
}
