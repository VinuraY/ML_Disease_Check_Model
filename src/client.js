const getPrediction = async (data) => {
    try {
        const url = process.env.API_URL || 'http://localhost:8080/predict';
        const response = await fetch(url, {
            method: 'POST',
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            throw new Error(`HTTP error status: ${response.status}`);
        }

        return await response.json();
    } catch (error) {
        console.error('Operation failed', error);
        return { error: 'An error occurred' };
    }
};
